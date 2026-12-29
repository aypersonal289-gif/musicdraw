#include <juce_audio_utils/juce_audio_utils.h>
#include <array>
#include <atomic>
using namespace juce;

static const char* names[6] = {"THROW","REVERSE","STUTTER","TAPE","DEMON","DOUBLER"};
static const uint32 colours[6] = {0xffff7a59,0xff4cc9f0,0xffc6f36b,0xfff78fd0,0xff9d8cff,0xffb8c4c2};
static String onId(int i)  { return "on"  + String(i); }
static String mixId(int i) { return "mix" + String(i); }

class MusicDraw : public AudioProcessor
{
public:
    AudioProcessorValueTreeState state { *this, nullptr, "STATE", layout() };
    std::array<std::atomic<uint64>, 5> masks {};
    std::array<std::atomic<float>, 256> peaks {};
    std::atomic<int> playStep { 0 };
    std::atomic<float> outPeak { 0 };

    MusicDraw() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo())
                                                  .withOutput("Out", AudioChannelSet::stereo()))
    {
        for (int i = 0; i < 6; ++i) { on[i] = state.getRawParameterValue(onId(i)); mix[i] = state.getRawParameterValue(mixId(i)); }
    }

    static AudioProcessorValueTreeState::ParameterLayout layout()
    {
        AudioProcessorValueTreeState::ParameterLayout l;
        for (int i = 0; i < 6; ++i) {
            l.add(std::make_unique<AudioParameterBool>(ParameterID{onId(i),1}, String(names[i]) + " On", i != 5));
            l.add(std::make_unique<AudioParameterFloat>(ParameterID{mixId(i),1}, String(names[i]) + " Mix", 0.0f, 1.0f, i == 5 ? 0.5f : 1.0f));
        }
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{"div",1}, "Stutter Division", StringArray{"1/4","1/8","1/16","1/32"}, 1));
        l.add(std::make_unique<AudioParameterFloat>(ParameterID{"level",1}, "Level dB", -24.0f, 12.0f, 0.0f));
        l.add(std::make_unique<AudioParameterFloat>(ParameterID{"width",1}, "Doubler Width", 0.0f, 1.0f, 0.7f));
        return l;
    }

    void prepareToPlay(double sr, int) override
    {
        rate = sr;
        capture.setSize(2, (int) (sr * 50.0)); capture.clear();
        echo.setSize(2, (int) (sr * 3.0));     echo.clear();
        head = echoHead = 0; internalPpq = 0;
        gain.fill(0); pos.fill(0); length.fill(1); inside.fill(false);
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override
    {
        return b.getMainInputChannelSet() == AudioChannelSet::stereo() && b.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }

    void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override
    {
        ScopedNoDenormals noDenormals;
        double bpm = 120.0, ppq = internalPpq;
        if (auto* ph = getPlayHead())
            if (auto p = ph->getPosition()) {
                bpm = p->getBpm().orFallback(120.0);
                if (p->getPpqPosition().hasValue()) {
                    if (! p->getIsPlaying()) return;
                    ppq = *p->getPpqPosition();
                }
            }
        bpm = jlimit(40.0, 300.0, bpm);
        const double spb = rate * 60.0 / bpm, inc = 1.0 / spb;
        const int size = capture.getNumSamples(), eSize = echo.getNumSamples();
        const float fade = (float) (1.0 / (0.005 * rate));
        const double slice = spb / double(1 << (int) state.getRawParameterValue("div")->load());
        const float level = Decibels::decibelsToGain(state.getRawParameterValue("level")->load());
        const float width = state.getRawParameterValue("width")->load();
        const int throwDelay = jmin(eSize - 1, (int) (spb * 0.75));
        std::array<uint64, 5> m; for (int e = 0; e < 5; ++e) m[e] = masks[e].load();
        float blockPeak = 0;

        for (int n = 0; n < buf.getNumSamples(); ++n, ppq += inc)
        {
            double loop = std::fmod(ppq, 16.0); if (loop < 0) loop += 16.0;
            const int step = jmin(63, (int) (loop * 4.0));

            for (int e = 0; e < 5; ++e) {
                const bool now = on[e]->load() > 0.5f && ((m[e] >> step) & 1);
                if (now) {
                    int a = step, b = step;
                    while (a > 0 && ((m[e] >> (a - 1)) & 1)) --a;
                    while (b < 63 && ((m[e] >> (b + 1)) & 1)) ++b;
                    pos[e] = (loop - a * 0.25) * spb;
                    length[e] = (b - a + 1) * 0.25 * spb;
                } else pos[e] += 1.0;
                inside[e] = now;
                gain[e] = jlimit(0.0f, 1.0f, gain[e] + (now ? fade : -fade));
            }

            const int bin = jmin(255, (int) (loop * 16.0));
            if (bin != lastBin) { peaks[bin] = 0; lastBin = bin; }

            for (int c = 0; c < 2; ++c) {
                float* out = buf.getWritePointer(c);
                const float in = out[n];
                capture.setSample(c, head, in);
                peaks[bin] = jmax(peaks[bin].load(), std::abs(in));
                auto read = [&](double delay) {
                    delay = jlimit(0.0, size - 2.0, delay);
                    double r = head - delay; if (r < 0) r += size;
                    const int i = (int) r; const float f = (float) (r - i);
                    return capture.getSample(c, i % size) * (1 - f) + capture.getSample(c, (i + 1) % size) * f;
                };
                float y = in;
                auto blend = [&](int e, float wet) { y += gain[e] * mix[e]->load() * (wet - y); };

                if (gain[1] > 0) blend(1, read(2.0 * pos[1]));
                if (gain[2] > 0) {
                    const double in_ = std::fmod(pos[2], slice);
                    const float edge = (float) jlimit(0.0, 1.0, jmin(in_, slice - in_) / (0.002 * rate));
                    blend(2, read(pos[2] - in_) * edge);
                }
                if (gain[3] > 0) {
                    const double p = jmin(pos[3], length[3]);
                    const float end = (float) jlimit(0.0, 1.0, (length[3] - p) / (0.02 * rate));
                    blend(3, read(p * p / (2.0 * length[3])) * end);
                }
                if (gain[4] > 0) {
                    const float ring = (float) std::sin(MathConstants<double>::twoPi * 55.0 * pos[4] / rate);
                    const float low = read(pos[4] * 0.5);
                    blend(4, std::tanh(2.0f * low * (0.6f + 0.4f * ring)));
                }

                const float tail = echo.getSample(c, (echoHead - throwDelay + eSize) % eSize);
                echo.setSample(c, echoHead, in * gain[0] + tail * 0.5f);
                if (on[0]->load() > 0.5f) y += tail * mix[0]->load();

                if (on[5]->load() > 0.5f) {
                    const float side = read((c == 0 ? 0.017 : 0.017 + 0.014 * width) * rate);
                    y = (y + side * mix[5]->load()) / (1.0f + 0.5f * mix[5]->load());
                }
                out[n] = y * level;
                blockPeak = jmax(blockPeak, std::abs(out[n]));
            }
            head = (head + 1) % size;
            echoHead = (echoHead + 1) % eSize;
            playStep = step;
        }
        internalPpq = ppq;
        outPeak = blockPeak;
    }

    ValueTree snapshot()
    {
        auto t = state.copyState();
        for (int e = 0; e < 5; ++e) t.setProperty("mask" + String(e), String((int64) masks[e].load()), nullptr);
        return t;
    }
    void restore(const ValueTree& t)
    {
        if (! t.hasType("STATE")) return;
        for (int e = 0; e < 5; ++e) masks[e] = (uint64) t.getProperty("mask" + String(e)).toString().getLargeIntValue();
        state.replaceState(t);
    }
    void getStateInformation(MemoryBlock& d) override { if (auto x = snapshot().createXml()) copyXmlToBinary(*x, d); }
    void setStateInformation(const void* d, int s) override { if (auto x = getXmlFromBinary(d, s)) restore(ValueTree::fromXml(*x)); }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "MUSIC DRAW"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}

private:
    AudioBuffer<float> capture, echo;
    double rate = 44100, internalPpq = 0;
    int head = 0, echoHead = 0, lastBin = -1;
    std::array<std::atomic<float>*, 6> on {}, mix {};
    std::array<double, 5> pos {}, length {};
    std::array<float, 5> gain {};
    std::array<bool, 5> inside {};
};

class Editor : public AudioProcessorEditor, private Timer
{
public:
    Editor(MusicDraw& p) : AudioProcessorEditor(p), proc(p)
    {
        for (int i = 0; i < 6; ++i) {
            toggle[i].setButtonText(names[i]);
            toggle[i].setColour(ToggleButton::textColourId, Colour(colours[i]));
            addAndMakeVisible(toggle[i]);
            setup(mix[i]);
            ba[i] = std::make_unique<AudioProcessorValueTreeState::ButtonAttachment>(p.state, onId(i), toggle[i]);
            sa[i] = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(p.state, mixId(i), mix[i]);
        }
        div.addItemList({"1/4","1/8","1/16","1/32"}, 1); addAndMakeVisible(div);
        da = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(p.state, "div", div);
        setup(level); setup(width);
        la = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(p.state, "level", level);
        wa = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(p.state, "width", width);
        for (auto* b : { &save, &load, &clear }) addAndMakeVisible(*b);
        clear.onClick = [this] { for (auto& m : proc.masks) m = 0; };
        save.onClick = [this] { choose(true); };
        load.onClick = [this] { choose(false); };
        setSize(900, 560);
        startTimerHz(30);
    }

    void paint(Graphics& g) override
    {
        g.fillAll(Colour(0xff0d1719));
        g.setColour(Colours::white); g.setFont(24.0f);
        g.drawText("MUSIC DRAW", 20, 10, 300, 32, Justification::centredLeft);
        g.setColour(Colour(0xffc6f36b));
        g.fillRect(660.0f, 22.0f, 220.0f * jmin(1.0f, proc.outPeak.load()), 8.0f);
        g.setColour(Colour(0xff4f7a78));
        for (int i = 0; i < 256; ++i) {
            const float h = jmin(1.0f, proc.peaks[i].load()) * 70.0f;
            g.fillRect(200.0f + i * 680.0f / 256, 130.0f - h, 2.0f, 2 * h + 1);
        }
        for (int e = 0; e < 5; ++e)
            for (int s = 0; s < 64; ++s) {
                const bool lit = (proc.masks[e].load() >> s) & 1;
                g.setColour(lit ? Colour(colours[e]) : Colour(s / 16 % 2 ? 0xff172528 : 0xff1d2e31));
                g.fillRect(200.0f + s * 680.0f / 64, 220.0f + e * 52.0f, 680.0f / 64 - 1, 46.0f);
            }
        g.setColour(Colours::white);
        g.fillRect(200.0f + proc.playStep.load() * 680.0f / 64, 60.0f, 2.0f, 420.0f);
        g.setFont(13.0f);
        g.drawText("Division stutter", 20, 500, 140, 16, Justification::left);
        g.drawText("Nivel (dB)", 180, 500, 180, 16, Justification::left);
        g.drawText("Ancho doubler", 380, 500, 180, 16, Justification::left);
    }

    void resized() override
    {
        for (int i = 0; i < 6; ++i) {
            const int y = i < 5 ? 220 + i * 52 : 90;
            toggle[i].setBounds(15, y, 170, 22);
            mix[i].setBounds(15, y + 22, 170, 22);
        }
        div.setBounds(20, 520, 130, 26); level.setBounds(180, 520, 180, 26); width.setBounds(380, 520, 180, 26);
        save.setBounds(600, 520, 85, 26); load.setBounds(695, 520, 85, 26); clear.setBounds(790, 520, 90, 26);
    }

    void mouseDown(const MouseEvent& e) override { draw(e); }
    void mouseDrag(const MouseEvent& e) override { draw(e); }

private:
    void draw(const MouseEvent& ev)
    {
        const int x = ev.x - 200, y = ev.y - 220;
        if (x < 0 || x >= 680 || y < 0 || y >= 260) return;
        const uint64 bit = uint64(1) << (x * 64 / 680);
        auto& m = proc.masks[y / 52];
        if (ev.mods.isRightButtonDown()) m = m.load() & ~bit; else m = m.load() | bit;
        proc.updateHostDisplay(AudioProcessor::ChangeDetails().withNonParameterStateChanged(true));
        repaint();
    }
    void choose(bool saving)
    {
        chooser = std::make_unique<FileChooser>("Preset", File::getSpecialLocation(File::userDocumentsDirectory), "*.mdraw");
        const int flags = FileBrowserComponent::canSelectFiles | (saving ? FileBrowserComponent::saveMode : FileBrowserComponent::openMode);
        chooser->launchAsync(flags, [this, saving](const FileChooser& fc) {
            auto f = fc.getResult();
            if (f == File()) return;
            if (saving) { if (auto x = proc.snapshot().createXml()) x->writeTo(f.withFileExtension("mdraw")); }
            else if (auto x = parseXML(f)) proc.restore(ValueTree::fromXml(*x));
        });
    }
    void setup(Slider& s) { s.setSliderStyle(Slider::LinearHorizontal); s.setTextBoxStyle(Slider::TextBoxRight, false, 45, 20); addAndMakeVisible(s); }
    void timerCallback() override { repaint(); }

    MusicDraw& proc;
    ToggleButton toggle[6];
    Slider mix[6], level, width;
    ComboBox div;
    TextButton save {"Guardar"}, load {"Cargar"}, clear {"Borrar"};
    std::unique_ptr<AudioProcessorValueTreeState::ButtonAttachment> ba[6];
    std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> sa[6], la, wa;
    std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> da;
    std::unique_ptr<FileChooser> chooser;
};

AudioProcessorEditor* MusicDraw::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new MusicDraw(); }
