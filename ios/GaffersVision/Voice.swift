// Spoken reminders during a drill, so a player who is not watching the screen still hears them.
// On-device speech (AVSpeechSynthesizer): no network. Unlike the start / end sounds, the voice plays
// even with the ring / silent switch on, and briefly lowers other audio (music) while it speaks.
//
// Loudness: plain speech at full volume was barely audible a few metres from the phone. So the
// phrase is rendered once to audio, its peak raised to full scale and its quiet parts boosted by
// a soft limiter (VoiceSettings.boost), and that clip is played through the speaker each time.
// If rendering fails, it falls back to plain speech. The phone's media volume still applies.
import AVFoundation

enum VoiceSettings {
    static let lookUpText = "Look up!"
    static let language = "en-US"
    /// While the head stays down, say "Look up" again every repeatS seconds. The first reminder
    /// comes with the head_down event, i.e. after the head has been down for Config.headDownMinS (1 s).
    static let repeatS = 5.0
    /// Soft-limiter drive: quiet parts get about this many times louder (3 = about +9.5 dB) while
    /// the peak stays at full scale. 1 = only raise the peak. Higher sounds louder and harsher.
    static let boost: Float = 3.0
    /// Speaking rate, 0-1 (AVSpeechUtteranceDefaultSpeechRate is 0.5); a little slower carries further.
    static let rate: Float = 0.45
}

/// Use from the main thread only.
final class Voice: NSObject, AVSpeechSynthesizerDelegate {
    /// After each reminder: where the sound went and how (for the on-screen voice check), e.g.
    /// "voice: Speaker, playback, loud clip". Called on the main thread.
    var onStatus: ((String) -> Void)?
    private let synthesizer = AVSpeechSynthesizer()
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var clip: AVAudioPCMBuffer?  // the loud "Look up", once rendered
    private var rendering = false
    private var playing = false
    private var sessionActive = false

    override init() {
        super.init()
        synthesizer.delegate = self
        engine.attach(player)
        renderClip()
    }

    func lookUp() {
        guard !playing, !synthesizer.isSpeaking else { return }  // never queue reminders up
        if let clip, play(clip) {
            report("loud clip")
            return
        }
        speakPlain()
        report(clip == nil ? "plain speech (clip not ready)" : "plain speech (engine failed)")
    }

    private var sessionError: String?

    /// The output route and category actually in use, so a quiet voice can be traced: a route of
    /// "Receiver" means the earpiece (very quiet), "Speaker" the loudspeaker.
    private func report(_ how: String) {
        let session = AVAudioSession.sharedInstance()
        let route = session.currentRoute.outputs.map { $0.portName }.joined(separator: "+")
        let category = session.category.rawValue.replacingOccurrences(of: "AVAudioSessionCategory", with: "")
        var text = "voice: \(route.isEmpty ? "no output" : route), \(category), \(how)"
        text += String(format: ", vol %.0f%%", session.outputVolume * 100)
        if let sessionError { text += ", error: \(sessionError)" }
        onStatus?(text)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
        if playing { finishClip() }
    }

    private func utterance() -> AVSpeechUtterance {
        let utterance = AVSpeechUtterance(string: VoiceSettings.lookUpText)
        utterance.voice = AVSpeechSynthesisVoice(language: VoiceSettings.language)
        utterance.rate = VoiceSettings.rate
        utterance.volume = 1.0
        return utterance
    }

    // MARK: Loud clip

    /// Renders the phrase to audio buffers (no sound), then makes it loud. Runs once, at launch.
    /// Each buffer is converted to float32 as it arrives (the synthesizer may reuse its buffers).
    private func renderClip() {
        guard !rendering, clip == nil else { return }
        rendering = true
        var pieces: [AVAudioPCMBuffer] = []
        var converter: AVAudioConverter?
        synthesizer.write(utterance()) { [weak self] buffer in
            guard let pcm = buffer as? AVAudioPCMBuffer else { return }
            if pcm.frameLength > 0 {
                if let piece = Voice.toFloat(pcm, &converter) { pieces.append(piece) }
                return
            }
            // An empty buffer marks the end.
            let loud = Voice.louder(Voice.joined(pieces))
            DispatchQueue.main.async {
                guard let self else { return }
                self.rendering = false
                self.clip = loud
            }
        }
    }

    /// One synthesizer buffer as a new mono float32 buffer at the same sample rate.
    private static func toFloat(_ pcm: AVAudioPCMBuffer, _ converter: inout AVAudioConverter?) -> AVAudioPCMBuffer? {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: pcm.format.sampleRate, channels: 1)
        else { return nil }
        if converter == nil || converter?.inputFormat != pcm.format {
            converter = AVAudioConverter(from: pcm.format, to: format)
        }
        guard let converter, let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: pcm.frameLength)
        else { return nil }
        var given = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, inputStatus in
            if given {
                inputStatus.pointee = .noDataNow
                return nil
            }
            given = true
            inputStatus.pointee = .haveData
            return pcm
        }
        return status == .error || out.frameLength == 0 ? nil : out
    }

    /// The float32 pieces as one buffer.
    private static func joined(_ pieces: [AVAudioPCMBuffer]) -> AVAudioPCMBuffer? {
        guard let format = pieces.first?.format else { return nil }
        let total = pieces.reduce(AVAudioFrameCount(0)) { $0 + $1.frameLength }
        guard total > 0, let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: total),
              let dst = out.floatChannelData?[0]
        else { return nil }
        for piece in pieces {
            guard let src = piece.floatChannelData?[0] else { return nil }
            let n = Int(piece.frameLength)
            (dst + Int(out.frameLength)).update(from: src, count: n)
            out.frameLength += AVAudioFrameCount(n)
        }
        return out
    }

    /// Peak to full scale, then y = tanh(boost * x) / tanh(boost): quiet parts gain about
    /// `boost` times, the peak stays at 1 and nothing clips.
    private static func louder(_ buffer: AVAudioPCMBuffer?) -> AVAudioPCMBuffer? {
        guard let buffer, let samples = buffer.floatChannelData?[0] else { return nil }
        let n = Int(buffer.frameLength)
        var peak: Float = 0
        for i in 0..<n { peak = max(peak, abs(samples[i])) }
        guard peak > 0 else { return nil }
        let drive = max(1, VoiceSettings.boost)
        let norm = tanh(drive)
        for i in 0..<n {
            samples[i] = tanh(drive * samples[i] / peak) / norm
        }
        return buffer
    }

    /// False if the audio engine could not start (then plain speech is used).
    private func play(_ clip: AVAudioPCMBuffer) -> Bool {
        activateSession()
        engine.disconnectNodeOutput(player)
        engine.connect(player, to: engine.mainMixerNode, format: clip.format)
        engine.mainMixerNode.outputVolume = 1.0
        player.volume = 1.0
        do {
            if !engine.isRunning { try engine.start() }
        } catch {
            return false
        }
        playing = true
        player.scheduleBuffer(clip, at: nil, options: [], completionCallbackType: .dataPlayedBack) { [weak self] _ in
            DispatchQueue.main.async { self?.finishClip() }
        }
        player.play()
        return true
    }

    private func finishClip() {
        player.stop()
        engine.stop()
        playing = false
        deactivateSession()
    }

    // MARK: Plain speech (fallback)

    private func speakPlain() {
        activateSession()
        synthesizer.speak(utterance())
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.deactivateSession() }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.deactivateSession() }
    }

    // MARK: Audio session

    /// Playback through the speaker (heard with the silent switch on); other apps' audio is lowered
    /// while we speak.
    /// Set every time, in case something else (the camera, MediaPipe) changed the category since.
    private func activateSession() {
        let session = AVAudioSession.sharedInstance()
        do {
            if session.category != .playback || session.mode != .default {
                try session.setCategory(.playback, mode: .default, options: [.duckOthers])
            }
            if !sessionActive {
                try session.setActive(true)
                sessionActive = true
            }
            sessionError = nil
        } catch {
            // The voice may still play (or be silenced); counting is unaffected. Shown on screen.
            sessionError = (error as NSError).localizedDescription
        }
    }

    /// Give other audio its volume back once a reminder is done.
    private func deactivateSession() {
        guard sessionActive, !playing, !synthesizer.isSpeaking else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        sessionActive = false
    }
}
