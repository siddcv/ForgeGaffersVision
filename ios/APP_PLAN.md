# App plan: login, navigation, home screen and local database

**Status:** plan only, nothing built yet (2026-12-14). Today the app is one screen: the live drill
(`ContentView.swift` + `LiveEngine.swift`) and its summary. This plan wraps that screen in a real app
shell: player profiles ("login"), a tab bar, a home screen and saved history.

## Decision needed first: what "login" means
The project rules say the app is **fully offline, with no cloud services or network calls in the core
flow**, because the target users are in low-connectivity regions. A login backed by a server breaks
that rule, so it is a choice for the team and the client, not just an implementation detail.

| Option | What it needs | Works offline | Fits the rules |
|---|---|---|---|
| **A. Local player profiles** (recommended to start) | nothing | yes | yes |
| B. Sign in with Apple + iCloud sync (CloudKit) | an Apple developer account | yes; syncs when online | mostly: Apple-only, no server of our own |
| C. Our own accounts (e.g. Supabase or Firebase) | a backend and a privacy policy | only with offline caching | needs client approval; also easier than B for a future Android version |

Start with **A**: it gives the full app (profiles, home, history, navigation) with no server. If a real
account is needed later (coaches, moving to a new phone), B or C can be added on top without changing
the screens or the data model.

## Screens
```
Launch
 └─ Who's training?        pick or create a player profile (the "login" for option A)
     └─ Tab bar
         ├─ Home            today's numbers, streak, a big START button, the last 3 sessions
         ├─ Train           pick drill → framing / alignment → live drill → summary → saved
         ├─ History         list of sessions → session detail
         └─ Profile         name, ball size, camera setup, settings, export data
```
- **Train** is today's `ContentView` flow almost unchanged; the drill picker lists `Drills.all` from
  `GaffersVisionCore` (only the tick-tock for now).
- **Session detail:** tick-tocks left / right, per-minute pace, head-down %, lost-control moments on
  a timeline, and the recorded video if it was kept.

## Database: SwiftData, on the phone
The app targets iOS 17, so SwiftData (Apple's built-in on-device database) needs no server and no
extra dependency.

| Model | Fields |
|---|---|
| `Player` | name, ball size, created date |
| `Session` | player, drill, date, duration, tick-tocks left / right, contacts, best minute and average pace, head-down %, lost-control count, video file (optional) |
| `SessionEvent` | session, kind, time, foot, value (the drill's event list, for the session timeline) |

When a drill ends, the summary `LiveEngine` already builds is saved as one `Session` with its events.
Everything stays on the phone; with option B, SwiftData can sync the same models through CloudKit.

## Code layout
```
ios/GaffersVision/
  App/        GaffersVisionApp, RootView (profile gate + TabView)
  Features/   Home/, Train/ (today's ContentView + LiveEngine), History/, Profile/
  Data/       Player, Session, SessionEvent (SwiftData models), SessionStore
  Vision/     PoseDetector, BallDetector, HeadPitchSampler, CameraSource (unchanged)
```
`swift/GaffersVisionCore` (the per-frame drill logic) does not change. XcodeGen picks up new files and
folders under `GaffersVision/` by itself, so `project.yml` needs no edits.

## Build order (test each step on the iPhone before the next)
1. **Tab shell and navigation:** `RootView` with the four tabs; Train shows today's drill screen.
2. **SwiftData models and saving:** each finished drill becomes a `Session` with its events.
3. **History:** session list and session detail.
4. **Home:** today's numbers, streak, recent sessions, START.
5. **Profiles:** the "Who's training?" picker; sessions belong to the chosen player.
6. **Later, only if decided:** sign-in (option B or C) and sync.

All of it can be written on any machine, but like the rest of the app it is built and tested on the
Mac with Xcode (`README.md`, `APPSTEPS.md`).

## Open questions
- Login option A, B or C (see above), and whether the client needs accounts at all in phase 1.
- Keep drill videos on the phone, and for how long (they take space).
- What the home screen should headline: tick-tocks per minute toward 150, head-down %, or lost control.
- Whether an Android version is planned (it affects option B vs C).
