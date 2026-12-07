import json
import math
import shutil
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from urllib.request import urlopen

import cyclopts

REVISION = "526cc497b73413ecd990200b926be9357c6e6b26"
SOURCE = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/universal_robots_ur5e"
PROFILE = Path(__file__).parent / "profiles/ur5e-pick-place.toml"
command_line = cyclopts.App(
    help="Prepare the pinned Menagerie UR5e fixture and station profile."
)


def fetch(name: str, path: Path) -> bytes:
    if not path.is_file():
        with urlopen(f"{SOURCE}/{name}", timeout=30) as response:
            content = response.read()
        path.write_bytes(content)
    return path.read_bytes()


def rpy(quat: str) -> str:
    values = [float(part) for part in quat.split()]
    w, x, y, z = (value / math.hypot(*values) for value in values)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return f"{roll:.12g} {pitch:.12g} {yaw:.12g}"


def origin(parent: ET.Element, item: ET.Element) -> None:
    ET.SubElement(
        parent,
        "origin",
        xyz=item.get("pos", "0 0 0"),
        rpy=rpy(item.get("quat", "1 0 0 0")),
    )


def box(parent: ET.Element, item: ET.Element) -> None:
    shape = ET.SubElement(parent, "collision")
    origin(shape, item)
    geometry = ET.SubElement(shape, "geometry")
    ET.SubElement(
        geometry,
        "box",
        size=" ".join(
            f"{2 * float(value):.12g}" for value in item.attrib["size"].split()
        ),
    )


def station_link(robot: ET.Element, body: ET.Element, parent: str) -> None:
    name = body.attrib["name"]
    link = ET.SubElement(robot, "link", name=name)
    for geom in body.findall("geom"):
        if geom.get("class") in {"collision", "eef_collision"}:
            box(link, geom)
    joint = body.find("joint")
    connection = ET.SubElement(
        robot,
        "joint",
        name=f"{name}_fixed" if joint is None else joint.attrib["name"],
        type="fixed" if joint is None else "revolute",
    )
    ET.SubElement(connection, "parent", link=parent)
    ET.SubElement(connection, "child", link=name)
    origin(connection, body)
    if joint is not None:
        lower, upper = (
            ("-3.1415", "3.1415") if name == "forearm_link" else ("-6.2831", "6.2831")
        )
        ET.SubElement(connection, "axis", xyz=joint.get("axis", "0 1 0"))
        ET.SubElement(
            connection, "limit", lower=lower, upper=upper, effort="150", velocity="1.5"
        )
    for child in body.findall("body"):
        station_link(robot, child, name)


def add_gripper(model: ET.Element, wrist: ET.Element) -> ET.Element:
    flange = wrist.find("site[@name='attachment_site']")
    assert flange is not None
    tool = ET.SubElement(
        wrist, "body", name="tool", pos="0 0.22 0", quat=flange.attrib["quat"]
    )
    ET.SubElement(
        tool,
        "geom",
        attrib={
            "class": "collision",
            "type": "box",
            "size": "0.038 0.026 0.021",
            "pos": "0 0 -0.072",
            "mass": "0.35",
            "rgba": "0.18 0.2 0.22 1",
        },
    )
    motor = ET.SubElement(tool, "body", name="gripper_drive", pos="0 0 -0.072")
    ET.SubElement(
        motor,
        "inertial",
        mass="0.03",
        pos="0 0 0",
        diaginertia="0.00003 0.00003 0.00003",
    )
    ET.SubElement(
        motor,
        "joint",
        name="gripper",
        type="hinge",
        axis="0 0 1",
        range="0 1",
        damping="0.2",
    )
    equality = ET.SubElement(model, "equality")
    for side, sign in (("left", 1), ("right", -1)):
        fixed = ET.SubElement(
            tool, "body", name=f"{side}_finger", pos=f"{sign * 0.006} 0 0"
        )
        ET.SubElement(
            fixed,
            "joint",
            name=f"{side}_slide",
            type="slide",
            axis=f"{sign} 0 0",
            range="0 0.032",
            damping="1",
        )
        ET.SubElement(
            fixed,
            "geom",
            type="box",
            size="0.006 0.012 0.024",
            pos="0 0 -0.019",
            mass="0.04",
            friction="1.5 0.02 0.001",
        )
        ET.SubElement(
            equality,
            "joint",
            joint1=f"{side}_slide",
            joint2="gripper",
            polycoef="0 0.032 0 0 0",
            solref="0.006 1",
        )
    actuator = model.find("actuator")
    assert actuator is not None
    ET.SubElement(
        actuator,
        "position",
        name="gripper",
        joint="gripper",
        kp="15",
        kv="0.35",
        ctrlrange="0 1",
        forcerange="-2 2",
    )
    custom = ET.SubElement(model, "custom")
    ET.SubElement(custom, "numeric", name="command_delay_seconds", data="0")
    return tool


@command_line.default
def main(output: Path) -> None:
    (output / "assets").mkdir(parents=True, exist_ok=True)
    source = fetch("ur5e.xml", output / "menagerie-ur5e.xml")
    fetch("LICENSE", output / "MENAGERIE_LICENSE")
    model = ET.fromstring(source)
    for mesh in model.findall("./asset/mesh"):
        name = mesh.attrib["file"]
        fetch(f"assets/{name}", output / "assets" / name)
    world = model.find("worldbody")
    assert world is not None
    base = world.find("body")
    assert base is not None
    for geom in base.iter("geom"):
        kind = geom.get("class")
        if kind in {"collision", "eef_collision"}:
            radius, length = (float(value) for value in geom.attrib["size"].split())
            geom.set("type", "box")
            geom.set(
                "size",
                f"{radius} {radius} {length + (radius if kind == 'collision' else 0)}",
            )
    wrist = base.find(".//body[@name='wrist_3_link']")
    assert wrist is not None
    add_gripper(model, wrist)
    # WHY: Model a gravity-balanced fixture so the arm holds its start posture before enable.
    for body in base.iter("body"):
        body.set("gravcomp", "1")
    for actuator in model.findall("actuator/general"):
        actuator.set("name", actuator.attrib["joint"])
        # WHY: A stiffer simulated position servo reduces static gravity sag at the tool.
        gain, damping = (3000, 150) if actuator.get("class") == "size1" else (8000, 450)
        actuator.set("gainprm", str(gain))
        actuator.set("biasprm", f"0 {-gain} {-damping}")
    for keyframe in model.findall("keyframe"):
        model.remove(keyframe)
    station = ET.Element("robot", name="ur5e-parallel-gripper")
    ET.SubElement(station, "link", name="mount")
    # ROBOT-SAFETY: Include the full swept volume of each finger in station collision checks.
    station_base = deepcopy(base)
    tool = station_base.find(".//body[@name='tool']")
    assert tool is not None
    for finger in tool.findall("body"):
        if finger.attrib["name"].endswith("_finger"):
            tool.remove(finger)
    for sign in (-1, 1):
        ET.SubElement(
            tool,
            "geom",
            attrib={
                "class": "collision",
                "size": "0.022 0.012 0.024",
                "pos": f"{sign * 0.022} 0 -0.019",
            },
        )
    station_link(station, station_base, "mount")
    ET.indent(station)
    ET.indent(model)
    ET.ElementTree(station).write(output / "ur5e.urdf", encoding="utf-8")
    ET.ElementTree(model).write(output / "ur5e.xml", encoding="utf-8")
    (output / "ur5e.mujoco.json").write_text(
        json.dumps(
            {
                "xml": "ur5e.xml",
                "camera_body": "tool",
                "gripper_bodies": ["left_finger", "right_finger"],
            }
        ),
        encoding="utf-8",
    )
    shutil.copyfile(PROFILE, output / "ur5e.toml")
    print(output / "ur5e.toml")


if __name__ == "__main__":
    command_line()
