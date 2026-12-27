# Metro procedures (synthetic)

Written for this project. These describe a fictional metro and are not any real
operator's procedures. Do not use them for real operations.

Each `##` section is one document: `## ID | Title`.

## GEN-01 | Severity levels for incidents

**Applies to:** every incident, when choosing a severity.

**Severity**
- Critical: immediate danger to people, or a whole line has stopped.
- High: trains are delayed or restricted, or a safety system has lost its backup.
- Medium: a station service is reduced and passengers are clearly affected.
- Low: a minor fault with a working alternative nearby.

**Rule:** if a specific procedure gives a severity, use that one. If the status is unknown, say so and do not assume the equipment is healthy.

## GEN-02 | Writing a clear incident description

**Applies to:** every incident, before it is raised.

**Include**
- What is faulty and where.
- The current status, with numbers where available.
- The effect on trains or passengers.
- The procedure used and the reason for the severity.

**Do not include** guesses about the cause. Write "cause not known" instead.

## PSD-01 | Platform screen door does not open

**Applies to:** platform screen doors that stay shut when a train is at the platform.

**Checks**
1. Confirm how many doors stay shut.
2. Ask station staff to open the affected door manually if passengers are waiting.
3. Direct passengers to the next working door.

**Severity**
- Medium: 1 or 2 doors do not open.
- High: more than 2 doors do not open.

**Raise an incident:** always.

## PSD-02 | Obstruction detected at a platform screen door

**Applies to:** a platform screen door that reopens repeatedly because its sensor detects an object.

**Checks**
1. Ask station staff to look for bags, litter or damage in the door track.
2. Clear the object and watch the door for two train arrivals.

**Severity**
- Low: the object is cleared and the door works normally.
- Medium: the door still reopens after it has been cleared.

**Raise an incident:** only if the door still reopens after clearing.

## PSD-03 | Platform screen door fails to close

**Applies to:** platform screen doors that stay open or stick after a train leaves.

**Checks**
1. Confirm how many doors do not close.
2. Post station staff at each open door to keep passengers back.
3. Trains enter the platform at reduced speed while any door is open.

**Severity**
- Medium: 1 or 2 doors do not close.
- High: more than 2 doors do not close, or any door does not close during peak service.

**Raise an incident:** always, because an open door exposes the track.

## TRD-01 | Train door fails to close

**Applies to:** a door on a train, not a platform screen door.

**Checks**
1. Ask the train operator to close the door again once.
2. If it fails, lock the door out of use and put a notice on it.
3. Take the train out of service at the end of its trip.

**Severity**
- Medium: one door is locked out and the train can continue.
- High: the train cannot move, or more than one door is affected.

**Raise an incident:** always.

## SIG-01 | Trackside signal failure

**Applies to:** a signal that is dark, stuck or showing the wrong indication.

**Checks**
1. Confirm which signal and which section of line are affected.
2. Trains pass the section at restricted speed, only with controller permission.
3. Increase the gap between trains.

**Severity**
- High: trains are running at restricted speed.
- Critical: trains cannot pass the section.

**Raise an incident:** always.

## SIG-02 | Loss of train detection

**Applies to:** track circuits or axle counters that show a section as occupied when it is empty, or cannot locate a train.

**Checks**
1. Treat the section as occupied until proven empty.
2. Confirm the position of every nearby train by radio.
3. Reset the detection section only after the track is confirmed clear.

**Severity**
- High: one section is affected.
- Critical: more than one section is affected, or a train cannot be located.

**Raise an incident:** always.

## SIG-03 | Track switch does not move or lock

**Applies to:** track switches, also called points, that do not reach or lock in position.

**Checks**
1. Stop trains from crossing the switch.
2. Try to move the switch once more from the control centre.
3. Send a track team to inspect it and secure it by hand.

**Severity**
- High: trains can be routed around the switch.
- Critical: the switch blocks the line.

**Raise an incident:** always.

## PWR-01 | Traction power feeder trip

**Applies to:** one electrical feeder for train power has tripped and the line is running on its backup.

**Checks**
1. Confirm that the backup feeder is carrying the load.
2. Limit the number of trains accelerating at once.
3. Do not reset the feeder until the power team agrees.

**Severity**
- High: the line is running on its backup feeder, because another fault would stop trains.

**Raise an incident:** always.

## PWR-02 | Total loss of traction power

**Applies to:** a section or line with no power for trains.

**Checks**
1. Stop trains from entering the section.
2. Find any train stopped in a tunnel and contact its operator.
3. Check that tunnel ventilation and emergency lighting are working.

**Severity**
- Critical: always.

**Raise an incident:** immediately.

## AFC-01 | Fare gates out of service

**Applies to:** ticket barriers at a station entrance that are offline or stuck.

**Checks**
1. Count the gates that are still working.
2. Send staff to manage queues.
3. Open the wide gate if a queue becomes unsafe.

**Severity**
- Low: fewer than 25% of gates are offline.
- Medium: 25% to 75% of gates are offline.
- High: more than 75% of gates are offline.

**Raise an incident:** when 25% or more of the gates are offline.

## AFC-02 | Card reader rejects payments

**Applies to:** fare gates that work but do not accept cards or phones.

**Checks**
1. Test the reader with a staff card.
2. Check whether other stations have the same problem.
3. Direct passengers to a working reader.

**Severity**
- Low: one station is affected.
- High: several stations are affected at once.

**Raise an incident:** when the fault lasts more than 10 minutes or affects several stations.

## ESC-01 | Escalator stopped

**Applies to:** an escalator, or moving stairs, that has stopped.

**Checks**
1. Confirm that nobody is hurt.
2. Block both ends of the escalator.
3. Direct passengers to the stairs, a lift or another escalator.

**Severity**
- Low: another escalator or a lift is available nearby.
- Medium: there is no other escalator or lift.
- High: somebody is hurt.

**Raise an incident:** always, so that repairs are scheduled.

## LFT-01 | Lift out of service

**Applies to:** a passenger lift, or elevator, that is not working.

**Checks**
1. Confirm that nobody is trapped inside.
2. Put up notices and announce the nearest step-free station.
3. Offer help to passengers who need step-free access.

**Severity**
- Low: another lift serves the same platform.
- Medium: the station has no step-free access.
- Critical: somebody is trapped.

**Raise an incident:** always.

## PID-01 | Passenger information displays wrong or blank

**Applies to:** platform screens that show wrong arrival times, old messages or nothing.

**Checks**
1. Compare the screens with the actual train positions.
2. Turn off screens that show wrong information.
3. Use announcements until the screens are correct.

**Severity**
- Low: the screens are blank and announcements are working.
- Medium: the screens show wrong information.

**Raise an incident:** when more than one screen is affected.

## CTV-01 | Loss of CCTV cameras

**Applies to:** station cameras with no picture or a frozen picture.

**Checks**
1. Confirm which areas cannot be seen.
2. Send staff to patrol those areas.
3. If a platform edge cannot be seen, tell the train controller.

**Severity**
- Medium: public areas cannot be seen.
- High: a platform edge cannot be seen.

**Raise an incident:** always.

## VEN-01 | Tunnel ventilation fan fault

**Applies to:** fans that move air and clear smoke from tunnels.

**Checks**
1. Confirm how many fans are still working.
2. Check that there is no smoke or fire alarm in the tunnel.
3. Avoid stopping trains in the affected tunnel.

**Severity**
- Medium: one fan has failed and the others are working.
- Critical: more than one fan has failed, or there is smoke.

**Raise an incident:** always.

## TRK-01 | Unauthorised person on the track

**Applies to:** any report of a person on the track or in a tunnel.

**Checks**
1. Stop trains in both directions immediately.
2. Ask for traction power to be switched off.
3. Call security and the emergency services.

**Severity**
- Critical: always.

**Raise an incident:** immediately. Do not wait for equipment checks.

## TRK-02 | Object or debris on the track

**Applies to:** litter, bags, tools or fallen material on the track.

**Checks**
1. Find out the size of the object and where it is.
2. Stop trains if it could strike or derail a train.
3. Remove it only after the controller confirms it is safe to enter the track.

**Severity**
- Low: light litter that trains can pass safely.
- High: trains have to stop while it is removed.

**Raise an incident:** when trains have to stop or slow down.
