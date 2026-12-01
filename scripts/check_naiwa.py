"""Headless Blender check of the exported asset, including animation loop seams."""
from pathlib import Path
import json
import struct
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
asset = Path(sys.argv[sys.argv.index("--")+1]) if "--" in sys.argv else Path(__file__).parent/"第九版"/"奶蛙.glb"
raw=asset.read_bytes()
doc=json.loads(raw[20:20+struct.unpack_from("<I",raw,12)[0]])
target_count=len(doc["meshes"][0]["extras"]["targetNames"])
morphs=set(doc["meshes"][0]["extras"]["targetNames"])
gaze={"EyeLook"+direction for direction in
      ("Left","Right","Up","Down","LeftUp","RightUp","LeftDown","RightDown")}
isolated={n for n in morphs if n.startswith("LaughArmSmooth")}
correctives={"LaughAxilla","PalmElbow","PalmRadiusHold","WalkHipL","WalkHipR"}|isolated
assert target_count == 27+len(correctives&morphs) and gaze <= morphs
assert not any("Shoulder" in n or n.startswith(("LaughLift","LaughCrown")) for n in morphs)
for clip in doc["animations"]:
    channel,=[c for c in clip["channels"] if c["target"]["path"]=="weights"]
    sampler=clip["samplers"][channel["sampler"]]
    times=doc["accessors"][sampler["input"]]
    assert times["min"]==[0] and doc["accessors"][sampler["output"]]["count"]==times["count"]*target_count, clip["name"]
    if isolated:
        a=doc["accessors"][sampler["output"]]
        view=doc["bufferViews"][a["bufferView"]]
        start=28+struct.unpack_from("<I",raw,12)[0]+view.get("byteOffset",0)+a.get("byteOffset",0)
        matrix=np.frombuffer(raw,dtype="<f4",count=a["count"],offset=start).reshape(-1,target_count)
        names=doc["meshes"][0]["extras"]["targetNames"]
        peaks=matrix[:,[names.index(n) for n in sorted(isolated)]]
        if clip["name"]!="laugh":
            assert not peaks.any(), (clip["name"],np.abs(peaks).max())
            print(f'ISOLATION {clip["name"]}: {len(peaks)} exported samples, max={np.abs(peaks).max():.3f}')
        else:
            assert peaks.max()>.99 and not peaks[:125].any() and not peaks[166:].any()
        if "PalmRadiusHold" in names:
            held=matrix[:,names.index("PalmRadiusHold")]
            fellow=matrix[:,names.index("PalmElbow")]
            assert np.array_equal(held,fellow) and (clip["name"]=="palm_fist" or not held.any())
for primitive in doc["meshes"][0]["primitives"]:
    assert all("NORMAL" in target for target in primitive["targets"])
    assert "WEIGHTS_1" not in primitive["attributes"]
bpy.ops.import_scene.gltf(filepath=str(asset.resolve()))
rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
skin = next(obj for obj in scene.objects if obj.type == "MESH" and obj.data.shape_keys)
keys = skin.data.shape_keys
owners = (rig, keys)
expected = {"idle", "walk", "run", "stifle", "laugh", "stumble", "palm_fist"}
assert {action.name for action in bpy.data.actions} == expected
assert skin.data.color_attributes and skin.find_armature() == rig
for side in ("L","R"):
    upper=rig.data.bones["forearm."+side].head_local-rig.data.bones["arm."+side].head_local
    assert 35<np.degrees(upper.angle((0,0,-1)))<45
    for part in ("arm","forearm"):
        assert rig.data.bones[part+"_twist."+side].parent.name==part+"."+side
for v in skin.data.vertices:
    if .14 < abs(v.co.x) < .27 and v.co.y < -.14 and 1.03<v.co.z<1.21:
        names={skin.vertex_groups[g.group].name for g in v.groups if g.weight>.001}
        assert names <= {"hips","chest","head"}, (v.index, names)
assert "Grin" not in keys.key_blocks, "removed sideways grin must not be exported"
polygons = [tuple(p.vertices) for p in skin.data.polygons]
globe_front = []
for state in ("Basis", "LaughSquint"):
    points = [skin.matrix_world @ v.co for v in keys.key_blocks[state].data]
    surface = BVHTree.FromPolygons(points, polygons)
    hits = [surface.ray_cast((x,-1,1.513),(0,1,0))[0] for x in (-.095,.095)]
    assert all(hit is not None and hit.y < -.213 for hit in hits), (state, "recessed eyes", hits)
    globe_front.append([hit.y for hit in hits])
assert np.max(np.abs(np.subtract(*globe_front))) < .009, "eye globe receded as the lids closed"
for owner in owners:
    for track in owner.animation_data.nla_tracks:
        track.mute = True

feet = []
hands = []
sleeves = []
axial_groups = {skin.vertex_groups[name].index for name in ("hips", "chest", "head")}
body_indices = {v.index for v in skin.data.vertices if all(
    g.group in axial_groups for g in v.groups if g.weight > .001)}
body_polygons = [tuple(p.vertices) for p in skin.data.polygons if all(i in body_indices for i in p.vertices)]
for side in ("L", "R"):
    group = skin.vertex_groups["foot." + side].index
    feet.append([v.index for v in skin.data.vertices if any(
        g.group == group and g.weight > .8 for g in v.groups)])
    assert feet[-1]
    hand = skin.vertex_groups["hand." + side].index
    hands.append([v.index for v in skin.data.vertices if any(
        g.group == hand and g.weight > .99 for g in v.groups)][::4])
    assert hands[-1]
    # Check the arm itself. The shared seam with the chest naturally creases
    # in the armpit, while an elbow rolling inside out is always a defect.
    groups = {skin.vertex_groups[part+"."+side].index for part in ("arm","forearm","arm_twist","forearm_twist")}
    sleeve = {v.index for v in skin.data.vertices if sum(g.weight for g in v.groups if g.group in groups) > .9}
    edges, pairs = {}, []
    for face in skin.data.polygons:
        if face.area <= 5e-7 or not all(i in sleeve for i in face.vertices):
            continue
        for edge in face.edge_keys:
            previous = edges.get(edge)
            if previous is not None:
                if face.normal.dot(previous.normal) > .94:
                    pairs.append((previous.index, face.index))
            else:
                edges[edge] = face
    assert pairs
    sleeves.append(np.array(pairs).T)
graph = bpy.context.evaluated_depsgraph_get()
face_normals = np.empty((len(skin.data.polygons), 3), dtype=np.float32)

for name in sorted(expected):
    action = bpy.data.actions[name]
    for owner in owners:
        anim = owner.animation_data
        anim.action = action
        anim.action_slot = next(slot for slot in action.slots if slot.target_id_type == owner.id_type)
    start, end = map(int, action.frame_range)
    heights, positions, strengths = [], [], []
    ground, palm_height, body_height, root_y = [], [], [], []
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        obj = skin.evaluated_get(graph)
        p = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        obj.data.vertices.foreach_get("co", p.ravel())
        matrix = np.asarray(obj.matrix_world)
        world = p @ matrix[:3, :3].T + matrix[:3, 3]
        if name == "idle" and frame == start:
            resting_hands = world[hands[0]+hands[1]].copy()
        if name == "stifle":
            assert np.max(np.abs(world[hands[0]+hands[1]]-resting_hands)) < .001, (frame, "stifle moved hands")
            if frame == start+16:
                jaw=(np.abs(world[:,0])<.018)&(world[:,2]>1.30)&(world[:,2]<1.391)
                pouches=(world[:,1]<-.035)&(world[:,2]>1.348)&(world[:,2]<1.423)
                left,right=world[pouches,0].min(),world[pouches,0].max()
                assert min(-left,right)>.234 and abs(left+right)<.002, "uneven or narrow inflated cheeks"
                assert world[jaw,1].min()>-.250, "chin protrudes past tucked profile"
                for sign in (-1,1):
                    cheek = ((sign*first[:,0]>.08) & (sign*first[:,0]<.19) & (first[:,1]<-.04)
                             & (first[:,2]>1.32) & (first[:,2]<1.40))
                    assert np.max(sign*(world[cheek,0]-first[cheek,0]))>.045, "low cheek width"
                    assert np.min(world[cheek,1]-first[cheek,1])<-.050, "low cheek volume"
        if name in ("walk", "run"):
            # Outside-in casts use actual skinned geometry. A palm can be
            # hidden by the camera while remaining correctly outside the belly.
            body = BVHTree.FromPolygons(world, body_polygons)
            for sign, indices in zip((1, -1), hands):
                deepest = 0.
                for x, y, z in world[indices]:
                    hit = body.ray_cast((sign * 2, y, z), (-sign, 0, 0))[0]
                    if hit is not None:
                        deepest = max(deepest, sign * (hit.x - x))
                assert deepest < .004, (name, frame, "finger inside torso", deepest)
        if name == "walk":
            for side in ("L","R"):
                elbow=rig.matrix_world @ rig.pose.bones["forearm."+side].head
                wrist=rig.matrix_world @ rig.pose.bones["hand."+side].head
                assert elbow.z-wrist.z>.08, (frame,side,"raised wrist during walk")
        if name == "run":
            for side in ("L","R"):
                hip, knee, ankle = (rig.pose.bones[part+"."+side].head for part in ("thigh","shin","foot"))
                assert (hip-knee).angle(ankle-knee) > np.deg2rad(35), (frame, side, "pinched running knee")
        if name == "palm_fist" and frame == start+18:
            left, right = (np.array(rig.matrix_world @ rig.pose.bones["hand."+side].head) for side in ("L","R"))
            assert left[2]-right[2] > .25 and left[0]-right[0] > .25, "upper palm/lower fist pose"
            reach = [np.linalg.norm(world[indices]-wrist, axis=1).max() for indices,wrist in zip(hands,(left,right))]
            assert reach[0] > reach[1]+.024, "fingers should extend on the upper hand and curl into the low fist"
            assert rig.pose.bones["hips"].rotation_quaternion.to_euler().z > .4, "missing turned stance"
        if name != "palm_fist":
            assert keys.key_blocks["PalmFist"].value < .001, (name,frame,"gesture changed the hand shape")
        if name == "laugh":
            ground.append(world[:,2].min())
            body_height.append(world[:,2].max())
            if start+119 <= frame <= start+175:  # Raise, hold the crown, lower.
                obj.data.polygons.foreach_get("normal", face_normals.ravel())
                for left, right in sleeves:
                    folded = np.einsum("ij,ij->i", face_normals[left], face_normals[right]) < 0.
                    assert not folded.any(), (frame, "folded sleeve", int(folded.sum()))
        if name != "laugh":
            assert keys.key_blocks["LaughSquint"].value < .001, (name, frame, "unexpected laugh squint")
        heights.append([world[indices, 2].min() for indices in feet])
        positions.append([world[indices].mean(axis=0) for indices in feet])
        strengths.append([key.value for key in list(keys.key_blocks)[1:]])
        if name == "stumble":
            ground.append(world[:,2].min())
            palm_height.append(min(world[indices,2].min() for indices in hands))
            body_height.append(world[:,2].max())
            root_y.append((rig.matrix_world @ rig.pose.bones["hips"].head).y)
            if frame == end-2:
                resting = world.copy()
        if frame == start:
            first = world.copy()
    if name == "stumble":
        assert min(ground)>-.007, ("fall through floor", min(ground), np.argmin(ground))
        assert max(body_height) > 1.45 and body_height[-1] < .97, ("landing height", body_height[-1])
        assert min(palm_height[82:98]) < .033, ("palms never brace", min(palm_height[82:98]))
        assert root_y[0]-root_y[-1]>4 and np.max(np.diff(root_y))<.002, "forward travel"
        assert np.max(np.abs(resting-world))<.002, "hold the final supine pose"
        print("PASS stumble: ground, brace, height, displacement",min(ground),min(palm_height[82:98]),body_height[-1],root_y[-1]-root_y[0])
        continue
    assert np.max(np.abs(first - world)) < .001, (name, "loop seam")
    poses = np.array(positions)
    height = np.array(heights)
    channels = np.array(strengths).max(axis=0)
    if name in ("walk", "run"):
        assert np.min(np.ptp(poses[:, :, 1], axis=0)) > .20, (name, "stride")
        assert np.corrcoef(poses[:, 0, 1], poses[:, 1, 1])[0, 1] < -.75
        assert height.min() > -.015, (name, "below floor", height.min())
        assert np.min(height.max(axis=0)) > (.095 if name == "run" else .04)
        if name == "walk":
            assert height.min(axis=1).max() < .035, "walking support"
        else:
            assert height.min(axis=1).max() > .027, "running flight"
    else:
        expression = {"idle": "Blink", "laugh": "Laugh", "stifle": "Stifle", "palm_fist": "PalmFist"}[name]
        index = list(keys.key_blocks.keys()).index(expression) - 1
        curve = np.asarray(strengths)[:, index]
        assert curve[0] < .01 and curve[-1] < .01 and curve.max() > .65, (name, expression, channels)
        if name == "palm_fist":
            stance=np.linalg.norm(poses[:,0,:2]-poses[:,1,:2],axis=1)
            assert height[:18].min(axis=1).max() > .05 and height.min() > -.012, "missing hop or feet below floor"
            assert stance[18] > stance[0]+.18 and height[18].max() < .025, "feet should land apart"
            assert (curve[18:36] > .93).all(), "hold the gesture long enough to read the hands"
            assert height[46:].min(axis=1).max() < .02, "keep a foot planted during the return to idle"
        if name == "laugh":
            assert min(ground) > -.007 and max(ground) > .05, "laughing fall lost ground contact or its hop"
            assert max(body_height[294:310]) < .95 and body_height[-1] > 1.45, "missing supine hold or recovery"
            lid_index = list(keys.key_blocks.keys()).index("LaughSquint") - 1
            lids = np.asarray(strengths)[:, lid_index]
            assert np.any((curve > .93) & (lids < .08)), "eyes should reopen during the head lift"
            assert np.any((curve > .90) & (lids > .90)), "eyes should narrow while the body folds"
        if name == "stifle":
            assert np.all(curve[10:52] > .995), "quick inflation and still hold"
            tint=list(keys.key_blocks.keys()).index("BlushEase")-1
            assert np.allclose(np.asarray(strengths)[:,tint],4*curve*(1-curve),atol=.002), "floating cheek tint"
            assert np.max(np.delete(strengths,(index,tint),axis=1)) < .001, "stifle has another active expression"
    print("PASS", name, "frames", end-start, "lowest feet", height.min(axis=0).round(3),
          "flight", height.min(axis=1).max().round(3), "face", channels.round(2))
