// Port of src/drills/base.py and src/drills/__init__.py: what a drill provides, and the registry.
//
// A drill is the rule-based part specific to one exercise, built from the blocks in Blocks/. The engine
// (Metrics.step) runs the always-on parts for every drill (features, spatial lost control, head, reps per
// minute) and only the selected drill's rules, once per frame, with a DrillContext. To add a drill, follow
// docs/ADDING_A_DRILL.md in Python first, then add Drills/<Name>.swift here and register it in Drills.all.
import Foundation

/// What a drill sees on one frame, after the always-on parts have run.
public struct DrillContext: Sendable {
    public var features: Features
    public var events: [Event]  // this frame's always-on events so far: spatial lost_control / reset
    public var control: ControlState  // after this frame (control.lost)
}

/// A drill's state, which carries its rules: step returns the next state and the drill's events.
/// Must be pure and causal, with every threshold from cfg.
public protocol DrillState: Sendable {
    func step(_ ctx: DrillContext, _ cfg: Config) -> (any DrillState, [Event])
}

public struct DrillSpec: Sendable {
    public let name: String  // registry key, as in Python (--drill-type, manifest `drill` column)
    public let title: String  // shown to the player
    public let repKind: EventKind  // the headline event: counted per foot, and the per-minute rate
    public let countKinds: [EventKind]  // kinds counted per foot, headline first
    public let rhythmKind: EventKind?  // kind the rhythm check times (Detectors/Rhythm.swift), nil for none
    /// The drill's reps-per-minute goal, read from its own Config field (Python: DrillSpec.goal_field;
    /// tick-tock: ticktockPerMinuteGoal).
    public let perMinuteGoal: @Sendable (Config) -> Int
    public let initialState: any DrillState

    public init(name: String, title: String, repKind: EventKind, countKinds: [EventKind],
                rhythmKind: EventKind?, perMinuteGoal: @escaping @Sendable (Config) -> Int,
                initialState: any DrillState) {
        self.name = name
        self.title = title
        self.repKind = repKind
        self.countKinds = countKinds
        self.rhythmKind = rhythmKind
        self.perMinuteGoal = perMinuteGoal
        self.initialState = initialState
    }
}

public enum Drills {
    public static let tickTock = TickTock.spec
    public static let all: [DrillSpec] = [tickTock]
    public static let defaultDrill = tickTock

    /// A drill by name; "tick-tock" and "tick tock" find tick_tock, as in Python.
    public static func get(_ name: String) -> DrillSpec? {
        let key = name.lowercased().replacingOccurrences(of: "-", with: "_").replacingOccurrences(of: " ", with: "_")
        return all.first { $0.name == key }
    }
}
