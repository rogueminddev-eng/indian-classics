# Using the vehicles

Every vehicle has the same kinds of parts with the same names, so code written for one works for all of them. The lamps start switched off and the doors shut.

## Which file

| File | What it is |
| --- | --- |
| `<name>.glb` (site: **GLB**) | Full detail, in the paint you chose. Lamps, moving parts, lights and clips. |
| `<name>-light.glb` (site: **Game**) | The same vehicle in about 130,000 triangles. Everything that moves or lights is kept; the rest is joined by material. |
| `<name>-collision.glb` (in the Game ZIP) | Simple convex hulls for physics, called `Collision_…`. Not meant to be seen. |
| `<name>.fbx` | Full detail. One take for each clip. |
| `<name>.blend` | Full detail for Blender 5.4. Clips are actions; light sources are hidden. |
| OBJ, STL | Shape only. No lamps, pivots or clips. |

## Size and directions

- One unit is one metre. The origin is on the road, midway between the axles.
- GLB: up is **+Y**, the front faces **+X**, the vehicle's own left is **−Z**.
- Blender: up is +Z, the front faces +X, left is +Y.
- Many engines expect a model to face along Z. Put the vehicle in an empty parent and turn it there, not in the file.

## Lamps

Each lamp has up to four nodes:

| Node | Use |
| --- | --- |
| `Lamp_Tail_L` | The lens you see in daylight. Leave it alone. |
| `Lamp_Tail_L_On` | A glowing copy just in front of the lens, hidden by a scale of 0. **Set its scale to 1 to switch the lamp on**, and back to 0 for off. |
| `Mount_Tail_L` | An empty at the middle of the lamp. In GLB its **−Z** axis points the way the lamp shines. Put your own light or glow here. |
| `Light_HeadLow_L` | A real light source (`KHR_lights_punctual` in GLB) with its strength at 0. Only headlamps, brake, reversing and number-plate lamps have one. |

Names are `Lamp_` + function + side:

| Function | Meaning |
| --- | --- |
| `HeadLow`, `HeadHigh` | Low and high beam. High beam is used together with low beam. |
| `Position` | Sidelamp, pilot lamp or daytime lamp |
| `Tail`, `Brake` | Red rear lamps. Brake is brighter and sits over the tail lamp. |
| `Indicator_FL`, `_FR`, `_RL`, `_RR` | Amber indicators: front or rear, left or right |
| `Indicator_SL`, `_SR` | Side repeaters |
| `Reverse` | Reversing lamps, on cars |
| `Plate`, `Dial`, `Dial_Needles`, `Dial_Marks`, `FogFront`, `FogRear` | Number-plate lamp, instruments, fog lamps |

`_L` and `_R` are the vehicle's own left and right. A vehicle with one lamp has no side in the name. Not every vehicle has every lamp. Red and amber reflectors are not lamps and never light.

This way of switching needs nothing special from the program that opens the file, so it works in viewers that cannot animate a material.

## Moving parts

| Node | Turns about | Notes |
| --- | --- | --- |
| `Axle_FL` … `Axle_RR`, or `Axle_F`, `Axle_R` | its own Z in GLB | Angle in radians = distance ÷ wheel radius, negative to roll forward |
| `Steer_FL`, `Steer_FR` | its own Y in GLB | Cars. Carries the axle, so a wheel can steer and spin at once |
| `Suspension_FL` … | moves along Y | Cars. Carries the steering and the axle |
| `Bonnet_hinge`, `Boot_hinge`, `Tailgate_hinge`, `Hatch_hinge` | its own Z in GLB | Cars, where they open. The angle is in the facts under `lids` |
| `Suspension_F` | slides along the fork | Bikes. Carries the fork legs, mudguard and front wheel |
| `Suspension_R` | its own Z in GLB | Bikes. The rear arm, with the wheel and chain |
| `Shock_L`, `Shock_R` or `Shock`, with `…_lower` and `…_spring` | see the clip | Bikes. They follow the rear arm, so move them with the clip |
| `Chain_upper`, `Chain_lower`, `Chain_front`, `Chain_rear` | see below | Bikes |
| `Steering_wheel_pivot` | its own Y in GLB | Cars |
| `Door_FL_hinge` … | its own Y in GLB | 62° out. The Omni's rear doors slide instead |
| `Steering_pivot` | its own Y in GLB | Bikes. Carries the bars, lamp, fork and front wheel |
| `Clutch_lever_pivot`, `Front_brake_lever_pivot`, `Brake_pedal_pivot`, `Gear_pedal_pivot` | see the clip | Bikes, only where the model leaves room |
| `Clutch_pedal_pivot`, `Brake_pedal_pivot`, `Accelerator_pedal_pivot` | see the clip | Cars |
| `Side_stand_pivot` | see the clip | Bikes whose stand can swing down cleanly. An upright bike's stand ends just above the road; lean the bike to rest it |

The angles in the clips are as far as each part goes before it touches something. Real steering stops are close to these. On some bikes the rear arm may brush a bracket beside its pivot near the end of its travel.

The chain is four pieces. Each moves by one pair of links and then jumps back, which looks like a chain running round. `chain.wheel_degrees` in the facts is how far the rear wheel turns in one pass of `Chain_Run`, so set the clip's speed from the wheel: passes per second = wheel degrees per second ÷ `wheel_degrees`.

## Clips

| Clip | Loop | What it does |
| --- | --- | --- |
| `Rest` | | Everything parked and off. It is first, so a program that starts a clip by itself changes nothing. |
| `Wheels_Roll` | yes | One turn of the wheels |
| `Steer_Left`, `Steer_Right` | | From straight ahead to full lock |
| `Door_FL_Open` …, `Doors_Open` | | Play backwards to close |
| `Bonnet_Open`, `Boot_Open`, `Tailgate_Open`, `Hatch_Open` | | Cars, where they open. Play backwards to close. A lid with `after` in the facts opens only once the named one is open |
| `Suspension_Bounce` | | The wheels rise and fall under a still body. To keep them on the road, lower the vehicle by the same amount |
| `Chain_Run` | yes | Bikes. The chain moves on by one pair of links |
| `Wipers_Sweep` | yes | Only where the wipers can sweep the glass |
| `Clutch_Lever_Pull`, `Front_brake_Lever_Pull`, `Brake_pedal_Press`, `Gear_pedal_Press` | | Bikes, where that part can move |
| `Clutch_pedal_Press`, `Brake_pedal_Press`, `Accelerator_pedal_Press` | | Cars |
| `Side_Stand_Down` | | Bikes whose stand can move |
| `Indicators_Left`, `Indicators_Right`, `Hazard` | yes | 1.4 flashes a second |
| `Lights_Position`, `Lights_Low`, `Lights_High`, `Brake_Lights`, `Reverse_Lights`, `Fog_Lights` | yes | On for as long as they play |

Clips only touch the parts they need, so you can play several at once.

## Facts in the file

The `Vehicle` node of every GLB carries a `vehicle` object in its `extras`: length, width, height, wheelbase, track, wheel radius and centre, steering lock, how far bonnets and boots open, suspension travel, the list of clips, and for every lamp its function, nodes, colour, colour temperature, technology (`filament` or `led`), position, direction and light strength. `real_candela` is about what such a lamp gives; `suggested_intensity` suits a scene lit at about 1.

## Examples

### three.js

Tested with the copy of three.js in this repository.

```js
import * as THREE from 'three'
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js'

const gltf = await new GLTFLoader().loadAsync('ronin.glb')
const car = gltf.scene, facts = car.getObjectByName('Vehicle').userData.vehicle
scene.add(car)

// Switch every lamp of one function on or off.
function lamps(job, on) {
  for (const lamp of Object.values(facts.lamps)) {
    if (lamp.function !== job) continue
    car.getObjectByName(lamp.on_node).scale.setScalar(on ? 1 : 0)
    const light = lamp.light_node && car.getObjectByName(lamp.light_node)
    if (light) light.intensity = on ? lamp.suggested_intensity : 0
  }
}
lamps('low_beam', true)

// Flash the left indicators. Call mixer.update(seconds) in every frame.
const mixer = new THREE.AnimationMixer(car)
const play = name => mixer.clipAction(THREE.AnimationClip.findByName(gltf.animations, name)).play()
play('Indicators_Left')

// Open the doors and hold them open.
const doors = play('Doors_Open')   // cars only
doors.setLoop(THREE.LoopOnce).clampWhenFinished = true
```

### Blender

Tested in Blender 5.4.

```python
import bpy

def lamps(prefix, on):
    for o in bpy.data.objects:
        if o.name.startswith('Lamp_' + prefix) and o.name.endswith('_On'):
            if o.animation_data:
                o.animation_data.action = None      # out of any clip, so it stays as you set it
            o.scale = (on, on, on)
        if o.name.startswith('Light_' + prefix):
            o.hide_viewport = o.hide_render = not on

def play(clip):
    action = bpy.data.actions[clip]
    for slot in action.slots:
        part = bpy.data.objects.get(slot.name_display)
        if part:
            data = part.animation_data_create()
            data.action, data.action_slot = action, slot

play('Rest')      # everything parked first
play('Hazard')
lamps('HeadLow', 1)
```

The same `play` function is in the file as a text called `play_clip.py`: open it in the Text Editor, choose a clip and run it. Play `Rest` to park the vehicle again. In a .blend the lamps and doors can also be set by hand, as long as no clip is assigned to that part.

### Godot 4

Not tested. Drop the `-light.glb` into the project and attach this to the root of the imported scene.

```gdscript
extends Node3D

func lamps(prefix: String, on: bool) -> void:
    for n in find_children("Lamp_%s*_On" % prefix, "", true, false):
        n.scale = Vector3.ONE if on else Vector3.ZERO

func _ready() -> void:
    lamps("HeadLow", true)
    var player: AnimationPlayer = find_child("AnimationPlayer", true, false)
    player.get_animation("Hazard").loop_mode = Animation.LOOP_LINEAR
    player.play("Hazard")
```

Godot treats −Z as forwards: turn the parent by 90° about Y. For physics, add the collision GLB and make a convex shape from each mesh.

### Unity

Not tested. Import the FBX, or the GLB with Unity's glTFast package. Attach this to the vehicle.

```csharp
using UnityEngine;

public class VehicleLamps : MonoBehaviour
{
    public void Lamps(string prefix, bool on)
    {
        foreach (var t in GetComponentsInChildren<Transform>(true))
            if (t.name.StartsWith("Lamp_" + prefix) && t.name.EndsWith("_On"))
                t.localScale = on ? Vector3.one : Vector3.zero;
    }

    void Start() => Lamps("HeadLow", true);
}
```

Check which way the vehicle faces after import and turn it under an empty parent until it faces +Z. Tick **Loop Time** on the clips marked as loops. For physics use a `MeshCollider` with **Convex** ticked on each collision hull.

### Unreal Engine 5

Not tested. Import the GLB or FBX into a level (**File → Import Into Level**) so the parts stay separate. In the Blueprint, find each component whose name starts with `Lamp_HeadLow` and ends with `_On`, and use **Set Relative Scale 3D** with 1 for on and 0 for off. Unreal works in centimetres; the importer converts. Raise the intensity of the `Light_` components when the lamp is on. Use the collision hulls as simple collision.
