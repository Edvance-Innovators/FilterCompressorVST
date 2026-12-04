#include "PluginProcessor.h"
#include <cmath>
#include <algorithm>

FilterCompressorProcessor::FilterCompressorProcessor()
    : AudioProcessor (BusesProperties()
                        .withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
                        .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "Parameters", createParameterLayout())
{
}

juce::AudioProcessorValueTreeState::ParameterLayout FilterCompressorProcessor::createParameterLayout()
{
    std::vector<std::unique_ptr<juce::RangedAudioParameter>> params;

    params.push_back (std::make_unique<juce::AudioParameterFloat> ("cutoff", "Cutoff (Hz)",
        juce::NormalisableRange<float> (20.0f, 20000.0f, 1.0f, 0.3f), 2000.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> ("threshold", "Threshold (dB)",
        juce::NormalisableRange<float> (-60.0f, 0.0f, 0.1f), -18.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> ("ratio", "Ratio",
        juce::NormalisableRange<float> (1.0f, 20.0f, 0.1f), 4.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> ("attack", "Attack (ms)",
        juce::NormalisableRange<float> (0.1f, 200.0f, 0.1f, 0.5f), 10.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> ("release", "Release (ms)",
        juce::NormalisableRange<float> (5.0f, 1000.0f, 1.0f, 0.5f), 100.0f));
    params.push_back (std::make_unique<juce::AudioParameterFloat> ("makeup", "Makeup Gain (dB)",
        juce::NormalisableRange<float> (0.0f, 24.0f, 0.1f), 3.0f));

    return { params.begin(), params.end() };
}

void FilterCompressorProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;
    envelope = 0.0f;

    juce::dsp::ProcessSpec spec;
    spec.sampleRate = sampleRate;
    spec.maximumBlockSize = static_cast<juce::uint32> (samplesPerBlock);
    spec.numChannels = static_cast<juce::uint32> (getTotalNumOutputChannels());

    lowpassFilter.prepare (spec);
    lowpassFilter.setType (juce::dsp::StateVariableTPTFilterType::lowpass);
}

void FilterCompressorProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    // 1. Read parameters
    float cutoffHz    = apvts.getRawParameterValue ("cutoff")->load();
    float thresholdDb = apvts.getRawParameterValue ("threshold")->load();
    float ratio       = apvts.getRawParameterValue ("ratio")->load();
    float attackMs    = apvts.getRawParameterValue ("attack")->load();
    float releaseMs   = apvts.getRawParameterValue ("release")->load();
    float makeupDb    = apvts.getRawParameterValue ("makeup")->load();

    // 2. Apply Low-Pass Filter (matches Python scipy filter)
    lowpassFilter.setCutoffFrequency (cutoffHz);
    juce::dsp::AudioBlock<float> block (buffer);
    juce::dsp::ProcessContextReplacing<float> context (block);
    lowpassFilter.process (context);

    // 3. Apply Dynamic Compressor (exact port of Python loop)
    float attackCoeff  = std::exp (-1.0f / (0.001f * attackMs * static_cast<float> (currentSampleRate)));
    float releaseCoeff = std::exp (-1.0f / (0.001f * releaseMs * static_cast<float> (currentSampleRate)));

    int numChannels = buffer.getNumChannels();
    int numSamples  = buffer.getNumSamples();

    for (int sample = 0; sample < numSamples; ++sample)
    {
        float level = 0.0f;
        for (int ch = 0; ch < numChannels; ++ch)
            level = std::max (level, std::abs (buffer.getSample (ch, sample)));

        if (level > envelope)
            envelope = attackCoeff * envelope + (1.0f - attackCoeff) * level;
        else
            envelope = releaseCoeff * envelope + (1.0f - releaseCoeff) * level;

        float envDb = 20.0f * std::log10 (std::max (envelope, 1e-6f));
        float gainDb = 0.0f;

        if (envDb > thresholdDb)
        {
            float overDb = envDb - thresholdDb;
            float compressedDb = thresholdDb + (overDb / ratio);
            gainDb = compressedDb - envDb;
        }

        float linearGain = std::pow (10.0f, (gainDb + makeupDb) / 20.0f);

        for (int ch = 0; ch < numChannels; ++ch)
        {
            float processed = buffer.getSample (ch, sample) * linearGain;
            buffer.setSample (ch, sample, std::clamp (processed, -1.0f, 1.0f));
        }
    }
}

void FilterCompressorProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    std::unique_ptr<juce::XmlElement> xml (state.createXml());
    copyXmlToBinary (*xml, destData);
}

void FilterCompressorProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xmlState (getXmlFromBinary (data, sizeInBytes));
    if (xmlState != nullptr && xmlState->hasTagName (apvts.state.getType()))
        apvts.replaceState (juce::ValueTree::fromXml (*xmlState));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new FilterCompressorProcessor();
}

