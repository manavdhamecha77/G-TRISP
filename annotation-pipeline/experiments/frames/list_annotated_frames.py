import xml.etree.ElementTree as ET

tree = ET.parse("annotations.xml")
root = tree.getroot()

frames = sorted({
    int(box.get("frame"))
    for box in root.iter("box")
    if box.get("outside") == "0"
})

with open("frames.txt", "w") as f:
    for frame in frames:
        f.write(f"{frame}\n")

print(f"Found {len(frames)} unique frames.")