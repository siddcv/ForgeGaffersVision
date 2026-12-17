// Spoken reminders during a drill, so a player who is not watching the screen still hears them.
// On-device speech (AVSpeechSynthesizer): no network. Unlike the start / end sounds, the voice plays
// even with the ring / silent switch on, and briefly lowers other audio (music) while it speaks.
import AVFoundation

enum VoiceSettings {
    static let lookUpText = "Look up"
    static let language = "en-US"
    /// While the head stays down, say "Look up" again every repeatS seconds. The first reminder
    /// comes with the head_down event, i.e. after the head has been down for Config.headDownMinS (1 s).
    static let repeatS = 5.0
}

/// Use from the main thread only.
final class Voice: NSObject, AVSpeechSynthesizerDelegate {
    private let synthesizer = AVSpeechSynthesizer()
    private var sessionActive = false

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    func lookUp() {
        say(VoiceSettings.lookUpText)
    }

    func stop() {
        synthesizer.stopSpeaking(at: .immediate)
    }

    private func say(_ text: String) {
        guard !synthesizer.isSpeaking else { return }  // never queue reminders up behind each other
        activateSession()
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: VoiceSettings.language)
        utterance.volume = 1.0
        synthesizer.speak(utterance)
    }

    /// Playback (heard with the silent switch on); other apps' audio is lowered while we speak.
    private func activateSession() {
        guard !sessionActive else { return }
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playback, mode: .voicePrompt, options: [.duckOthers])
            try session.setActive(true)
            sessionActive = true
        } catch {
            // No audio session: the speech may still play (or be silenced); counting is unaffected.
        }
    }

    /// Give other audio its volume back once a reminder is done.
    private func deactivateSession() {
        guard sessionActive, !synthesizer.isSpeaking else { return }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        sessionActive = false
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.deactivateSession() }
    }

    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        DispatchQueue.main.async { self.deactivateSession() }
    }
}
