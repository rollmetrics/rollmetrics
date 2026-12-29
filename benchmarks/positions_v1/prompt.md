# Test prompt

Same prompt and settings for `gemini-4-hydrogen` and `gemini-4-neon`: silent 480p clip, 2 frames per second, low thinking,
one answer per clip. The model is told whether to name a position, a transition or a submission. It is never given the
commentary, the athletes or the event.

It answers in JSON: `what_you_see`, `name`, `second_choice` (both limited to the list) and `confidence` (0 to 1).

## Positions

```text
This is a short silent clip from a professional no-gi submission grappling match.
Which position are the two athletes holding? If it changes during the clip, name the one they are in for most of the last 10 seconds.

Pick exactly one name from this list, as specific as you can be sure of:
On the feet
  standing: Both on their feet, not tied up.
  clinch: On the feet, tied up chest to chest or around the body: body lock, over-under, double underhooks, collar tie.
Front headlock and turtle
  front_headlock: Attacker in front, controlling the head (and often an arm), chest over the head or shoulders.
  turtle: Bottom athlete on hands or elbows and knees, attacker beside or behind without hooks or seat belt.
Guard
  closed_guard: Bottom athlete's legs locked around the top athlete's body.
  rubber_guard: Closed guard with the shin pulled high across the back: rubber guard, mission control, williams guard, high guard.
  open_guard: Bottom athlete faces the top one with legs between them, not locked. Any open guard without its own spot.
  seated_guard: Open guard sitting up, without both butterfly hooks. Includes shin to shin.
  butterfly_guard: Both of the guard player's feet hooked inside the top athlete's thighs.
  x_guard: Under a standing or kneeling opponent with both legs wrapped or hooked on one of their legs: X guard, single leg X, waiter guard.
  k_guard: Guard with one leg over the far hip and a scoop grip under the near leg.
  de_la_riva: One leg hooked around the outside (or inside, reverse) of the lead leg.
Half guard
  half_guard: Bottom athlete's legs trap one of the top athlete's legs. Includes deep half, half butterfly and lockdown.
  knee_shield: Half guard with the bottom athlete's upper knee across the chest or hip: knee shield, Z guard.
Leg entanglements
  leg_entanglement: Legs wrapped around the leg of an opponent who is sitting or lying, to attack it. Includes ashi garami and outside ashi.
  fifty_fifty: Each athlete's legs wrapped around the other's leg, mirror image: 50/50, backside 50/50, 80/20.
  saddle: Legs triangled on the inside: saddle, honey hole, inside sankaku, cross ashi, inside triangle.
  false_reap: Guard player's leg crossed over the front of the opponent's thigh or hip like a reap, legs not locked. Used to off-balance, reach the back or enter the legs.
Side pins
  side_control: Top athlete past the legs, chest on chest from the side. Includes scarf hold, side smash.
  north_south: Top athlete chest on chest, heads pointing opposite ways.
  knee_on_belly: Top athlete's knee on the belly or chest.
Mount
  mount: Top athlete sits on the torso with both knees past. In three-quarter mount a foot may still be caught.
Back
  back_control: Behind the opponent with hooks or seat belt, on the ground or standing. Includes crucifix and truck.
  body_triangle: Back control with the legs locked in a figure four around the body.

Judge only from the bodies, not from on-screen text. Give your best answer even if unsure.
```

## Transitions

```text
This is a short silent clip from a professional no-gi submission grappling match.
Which move does one athlete complete? If there is more than one, name the main one in the last 12 seconds.

Pick exactly one name from this list, as specific as you can be sure of:
Takedowns
  takedown: Taking a standing opponent to the ground. Any takedown without its own spot.
  single_leg: Takedown by grabbing one leg, from the feet or coming up from guard. Includes low, high, snatch singles and high crotch.
  double_leg: Takedown on both legs, including blast double.
  ankle_pick: Takedown by picking the ankle or tapping the knee.
  trip_foot_sweep: Takedown with a trip, foot sweep or leg hook.
  throw: Hip, shoulder or sacrifice throw, suplex.
  go_behind: Getting past the arms on the feet or knees: slide by, throw by, duck under, shuck.
Set-ups
  arm_drag: Pulling the arm across. Count it only if it got them something: the back, a takedown or a clear angle behind.
  snap_down: Pulling the head down so the opponent ends in a front headlock or on hands and knees.
Guard pulls
  guard_pull: Going from standing to guard on purpose: sitting, pulling or jumping guard.
Sweeps and stand-ups
  sweep: Bottom athlete ends on top. Includes reversals and named sweeps.
  stand_up: Bottom athlete only gets up to the feet or knees: wrestle up, technical stand up.
Guard passes
  guard_pass: Top athlete gets past the legs. Any pass without its own spot.
  knee_cut: Pass with the knee sliding across the thigh: knee cut, knee slide, knee slice.
  leg_drag: Pass by pulling the leg across the body.
  body_lock_pass: Pass with the arms locked around the hips.
  stack_pass: Pass by folding the opponent: stack, double under, over-under.
  smash_pass: Pass with pressure pinning the legs together or flat.
  backstep: Pass with the hip turned and the leg stepped back over: backstep, long step. Count it only if they got past the legs.
  cartwheel_pass: Pass by going over the top: cartwheel, float, jump.
Leg entries and inversions
  leg_entry: Entering a leg entanglement: imanari roll, saddle entry, entry from K guard.
  inversion: Guard player rolls upside down or under: inversion, granby, spinning under.
Back takes
  back_take: Getting to the back.
  berimbolo: Rolling under from guard to the back: berimbolo, baby bolo, crab ride.
Mount takes
  mount_take: Getting to mount from another top position.
Escapes
  guard_recovery: Bottom athlete escapes and ends in guard or half guard. Always use this, not pin_escape, when they end in a guard.
  pin_escape: Leaving side control, mount, front headlock or another pin and ending anywhere other than a guard.
  back_escape: Escaping back control or the body triangle.

Judge only from the bodies, not from on-screen text. Give your best answer even if unsure.
```

## Submissions

```text
This is a short silent clip from a professional no-gi submission grappling match.
The match ends by submission at about the end of this clip. Which submission is it?

Pick exactly one name from this list, as specific as you can be sure of:
Arm chokes
  guillotine: Front choke with the head under the attacker's armpit and the arm around the neck.
  rear_naked_choke: Choke from behind with the arm.
  arm_triangle: Head and arm choke from the top or side.
  darce: Front choke with the arm threaded under the near arm to the neck.
  anaconda: Front choke with the arm threaded from the neck to under the arm.
Leg chokes
  triangle: Choke with the legs around neck and one arm, from any side.
  gogoplata: Choke with the shin or foot across the throat.
Arm locks
  armbar: Straight elbow lock, from any position.
  choi_bar: Armbar from half guard on the overhooked arm.
  kimura: Shoulder lock, arm bent behind the back.
  omoplata: Shoulder lock with the legs: omoplata, tarikoplata, baratoplata.
Leg locks
  heel_hook: Twisting the knee by the heel.
  inside_heel_hook: Heel hook with the foot across the attacker's body to the far armpit, usually from saddle or 50/50.
  straight_foot_lock: Foot stretched straight or crushed: ankle lock, foot lock, achilles, estima.
  toe_hold: Foot twisted by the toes with a figure four.
  kneebar: Knee stretched straight.
  calf_slicer: Shin or arm wedged behind the knee to crush the calf.
Neck cranks and twisters
  neck_crank_smother: Neck or face crank, jaw pressure, smother, can opener.

Judge only from the bodies, not from on-screen text. Give your best answer even if unsure.
```
