# Friday: a voice-controlled robot drawing arm

Built at the UCSC AI Hackathon (October 2026) by Dhruva Uppaluri, Shubh Mehta, Harsh Gupta
and Rishi Chandrasekaran.

Say "Friday, draw a smiley face" and a low-cost SO-101 robot arm draws it on paper, asks how
it looked, and adjusts the next attempt based on what you say.

## Why

The standard SO-101 demo is picking up a cube, which makes it hard to tell whether the robot
is improving. A drawing shows every error, and anyone can describe what's wrong in plain
words, like "the eyes are too close." We built a voice agent around that idea, so spoken
feedback directly changes the next drawing.

## What we achieved

- **The full voice loop ran live.** On October 11 a spoken request on a Mac went through an
  ElevenLabs voice agent, over SSH to the AMD controller, and to the physical arm. Both
  saved drawings, a smiley face and the number 9, completed, and the operator called the 9
  "perfect" by voice.
- **Pen-tip calibration from arm poses.** We touched one dot from six arm poses and solved a
  least-squares fit for the pen-tip offset. It came out at about 38.5 mm, close to the
  measured 1.5 inches.
- **A servo response model fitted from recordings, without force sensors.** We modelled the
  follower servos as a delayed first-order response across seven recordings, plus a small
  correction for pen height. With one recording held out at a time, the mean height error
  was 5.93 mm.
- **Feedback that persists.** Approving a drawing records +1 and keeps that exact version.
  Rejecting it records −1 and proposes a bounded change to one of four parameters: lift
  height, the 9's stem length, smile depth, or eye spacing.

![Leader command, predicted follower and recorded follower for one recording](friday_voice_drawing_and_friction_model/analysis/examples/follow_leader_214924/prediction_vs_recorded.png)

## How it works

1. Teleoperate a drawing with the leader arm and record the follower's motion at about 30 Hz.
2. Convert joint angles to pen-tip coordinates using the calibrated geometry.
3. Smooth the demonstration, or generate a shape such as two eye dots and a smile arc.
4. Solve pen-tip inverse kinematics to get joint commands, with smooth starts and stops.
5. Run the drawing on the arm, then ask the user for feedback and save or revise it.

## What went wrong, and what we changed

- **The shoulder slumped** in a hover test and pushed the pen into the paper, so we dropped
  fully autonomous drawing and replayed paths derived from demonstrations.
- **Geometry is imprecise:** repeated touches of one dot disagreed by about 10 mm, and the
  four paper corners did not close by about 22 mm.
- **Two processes fought over one arm's serial ports**, so the controller now allows a
  single owner.
- **The Bluetooth speaker would not pair with the AMD PC**, so the voice client moved to a Mac
  and only the tool calls travel over SSH.
- **The optional OpenAI step ran out of API credits** during testing. It was only tested with
  mocked responses; the working path sends feedback from ElevenLabs straight to the bounded
  planner.

## Limits

Drawing quality was judged by the operator, in one session; ink and pen pressure were not
measured. The live loop has run end to end once, so repeatability is untested. The servo
response model is evaluated offline and does not yet correct the arm while it draws. This is
feedback-driven adjustment with saved preferences, not a trained reinforcement-learning
policy.

## Running it

Offline tests (no robot needed):

```bash
python -m pip install numpy
python -m unittest discover -s voice/feedback -p 'test_*.py'
```

Voice dry run, which does not move the robot: install `elevenlabs[pyaudio]`, set
`ELEVENLABS_API_KEY` and `ELEVENLABS_AGENT_ID`, configure the five client tools described in
[the voice setup](voice/feedback/README.md), then run:

```bash
python voice/feedback/elevenlabs_bridge.py
```

Physical mode (`--physical`) needs the LeRobot station with its serial devices, calibration,
pen mount and paper layout. See [the voice setup](voice/feedback/README.md) and
[Mac voice over SSH](voice/feedback/MAC_VOICE.md).

## Repository map

| Folder | Contents |
| --- | --- |
| `roboalgo/` | servo response model, validation, saved 9 and smiley routines ([README](roboalgo/README.md), [routines](roboalgo/examples/PHYSICAL_ROUTINES.md)) |
| `voice/feedback/` | ElevenLabs bridge, feedback controller, bounded planner, tests |
| `friday_voice_drawing_and_friction_model/` | recordings, model fitting, shape generation, MuJoCo drawing experiments ([README](friday_voice_drawing_and_friction_model/README.md)) |
| `hardware/drawing/` | earlier physical-session archive: calibration, recorder, fault history |
| `handoffs/` | session notes ([start here](handoffs/START-HERE.md)) |
| `so101_sim/model/` | SO-101 arm model and meshes used by the simulations |

Paper is 220 × 275 mm, with a 170 × 235 mm drawing area. Saved routines depend on the same
physical setup and calibration.

## Attribution

The SO-101 models and meshes come from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101)
under the [Apache 2.0 license](so101_sim/model/LICENSE-APACHE-2.0).
