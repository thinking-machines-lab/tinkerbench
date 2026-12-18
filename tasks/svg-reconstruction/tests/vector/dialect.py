"""The SVG dialect of a reply: a closed set of static elements and attributes, with limits.

check(svg) gives None for a document of the dialect, else the reason why it is not one.
canonical(svg) writes such a document in one spelling: sorted attributes, numbers in their
shortest form, no space between elements. The token limit of a reply counts this form.

Only the names in ATTRS are allowed: an unknown element or attribute, an attribute with a
namespace or a prefix, text, a comment, a DOCTYPE or entity, a processing instruction other than
the XML declaration, an element of another namespace, style, href and on* attributes are outside
the dialect. Every number is in [-1024, 1280]. Paint is a name of COLORS, #hex, rgb()/rgba() or
url(#id) of a gradient; clip-path is url(#id) of a clipPath. Paths use only the absolute commands
M L H V C Q Z. Transforms are translate, scale (1/16 to 16 for each factor) and rotate (-360 to
360). LIMITS caps the document.
"""

import html
import math
import re
from xml.etree import ElementTree as ET

SVG = "http://www.w3.org/2000/svg"
MAX_BYTES = 64 * 1024
LOW, HIGH = -1024.0, 1280.0
LIMITS = {"depth": 8, "elements": 64, "paintables": 48, "paths": 32, "path_segments": 512,
          "vertices": 768, "gradient_stops": 32, "clips": 8, "transform_depth": 4}  # fmt: skip
PAINTABLES = {"rect", "circle", "ellipse", "polygon", "path"}
GRADIENTS = {"linearGradient", "radialGradient"}
CONTAINERS = {"svg", "g", "defs", "clipPath"}
STRUCTURE = {"defs", "stop", "clipPath"} | GRADIENTS  # elements without the COMMON attributes
COMMON = {"id", "fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity",
          "fill-rule", "stroke-linecap", "stroke-linejoin", "transform", "clip-path"}  # fmt: skip
ATTRS = {
    "svg": {"viewBox", "width", "height", "preserveAspectRatio"},
    "g": set(),
    "defs": set(),
    "rect": {"x", "y", "width", "height", "rx", "ry"},
    "circle": {"cx", "cy", "r"},
    "ellipse": {"cx", "cy", "rx", "ry"},
    "polygon": {"points"},
    "path": {"d"},
    "linearGradient": {"id", "x1", "y1", "x2", "y2", "gradientUnits", "gradientTransform",
                       "spreadMethod"},
    "radialGradient": {"id", "cx", "cy", "r", "fx", "fy", "fr", "gradientUnits",
                       "gradientTransform", "spreadMethod"},
    "stop": {"offset", "stop-color", "stop-opacity"},
    "clipPath": {"id", "clipPathUnits", "transform"},
}  # fmt: skip
CHOICES = {  # attribute: (its default, the allowed values)
    "fill-rule": ("nonzero", {"nonzero", "evenodd"}),
    "stroke-linecap": ("butt", {"butt", "round", "square"}),
    "stroke-linejoin": ("miter", {"miter", "round", "bevel"}),
    "gradientUnits": ("objectBoundingBox", {"objectBoundingBox", "userSpaceOnUse"}),
    "spreadMethod": ("pad", {"pad", "reflect", "repeat"}),
    "clipPathUnits": ("userSpaceOnUse", {"userSpaceOnUse", "objectBoundingBox"}),
    "preserveAspectRatio": ("xMidYMid meet", {"none", "xMinYMin meet", "xMidYMid meet",
                            "xMaxYMax meet", "xMinYMin slice", "xMidYMid slice",
                            "xMaxYMax slice"}),
}  # fmt: skip
COLORS = {"black", "silver", "gray", "white", "maroon", "red", "purple", "fuchsia", "green",
          "lime", "olive", "yellow", "navy", "blue", "teal", "aqua", "orange", "transparent",
          "none"}  # fmt: skip
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
TOKEN = re.compile(rf"(?P<command>[MLHVCQZ])|(?P<number>{NUMBER.pattern})|(?P<separator>[\s,]+)")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
URL = re.compile(r"url\(\s*#([A-Za-z_][A-Za-z0-9_.-]{0,63})\s*\)")
HEX = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")
CSS = r"(?:\d+(?:\.\d*)?|\.\d+)%?"
RGB = re.compile(rf"rgba?\(\s*({CSS})\s*,\s*({CSS})\s*,\s*({CSS})(?:\s*,\s*({CSS}))?\s*\)")
TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^()]*)\)")
ARITY = {"translate": (1, 2), "scale": (1, 2), "rotate": (1, 3)}
PATH_ARITY = {"M": (2, 1), "L": (2, 1), "H": (1, 1), "V": (1, 1), "C": (6, 3), "Q": (4, 2)}


class Outside(ValueError):
    """The document is not in the dialect."""


def check(svg):
    """None if `svg` (str or bytes) is a document of the dialect, else the reason."""
    try:
        canonical(svg)
    except Outside as exc:
        return str(exc)
    return None


def parse(svg):
    """(root element, counts) of a document of the dialect; Outside if it is not one. The
    counts are those of LIMITS and "bytes"."""
    try:
        raw = svg.encode() if isinstance(svg, str) else bytes(svg)
        text = raw.decode()
    except UnicodeError:
        raise Outside("not UTF-8") from None
    if len(raw) > MAX_BYTES:
        raise Outside(f"more than {MAX_BYTES} bytes")
    if "\x00" in text:
        raise Outside("a NUL byte")
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.IGNORECASE):
        raise Outside("a DOCTYPE or entity declaration")
    if re.search(r"<\?(?!xml(?:\s|\?>))", text, re.IGNORECASE):
        raise Outside("a processing instruction")
    if "<!--" in text:
        raise Outside("a comment")
    try:
        root = ET.fromstring(raw, parser=ET.XMLParser(target=ET.TreeBuilder()))
    except (ET.ParseError, ValueError) as exc:
        raise Outside(f"malformed XML: {exc}") from None
    if local(root.tag) != "svg":
        raise Outside("the root element is not svg")
    counts = dict.fromkeys(LIMITS, 0) | {"bytes": len(raw)}
    ids, refs = {}, []
    walk(root, 1, 0, None, counts, ids, refs)
    for owner, attribute, target in refs:
        wanted = {"clipPath"} if attribute == "clip-path" else GRADIENTS
        if ids.get(target) not in wanted:
            raise Outside(f"{owner} {attribute} refers to a missing or wrong #{target}")
    return root, counts


def local(name):
    """The name without the SVG namespace. Another namespace or a prefix is not allowed."""
    if name.startswith("{"):
        namespace, name = name[1:].split("}", 1)
        if namespace != SVG:
            raise Outside(f"the namespace {namespace}")
    elif ":" in name:
        raise Outside(f"the prefixed name {name}")
    return name


def add(counts, name, amount=1, peak=False):
    counts[name] = max(counts[name], amount) if peak else counts[name] + amount
    if counts[name] > LIMITS[name]:
        raise Outside(f"more than {LIMITS[name]} {name}")


def walk(element, depth, transforms, parent, counts, ids, refs):
    tag = local(element.tag)
    if tag not in ATTRS:
        raise Outside(f"the element {tag}")
    add(counts, "elements")
    add(counts, "depth", depth, peak=True)
    if (element.text and element.text.strip()) or (element.tail and element.tail.strip()):
        raise Outside("text content")
    if tag == "svg" and parent is not None:
        raise Outside("a nested svg")
    if tag == "defs" and parent != "svg":
        raise Outside("defs outside the root")
    if tag in GRADIENTS | {"clipPath"} and parent != "defs":
        raise Outside(f"{tag} outside defs")
    if tag == "stop" and parent not in GRADIENTS:
        raise Outside("stop outside a gradient")
    if parent in GRADIENTS and tag != "stop":
        raise Outside("a gradient child that is not a stop")
    if parent == "clipPath" and tag not in PAINTABLES | {"g"}:
        raise Outside(f"{tag} in clipPath")
    if parent not in CONTAINERS | GRADIENTS | {None}:
        raise Outside(f"a child of {parent}")
    for kind, name in (("paintables", PAINTABLES), ("paths", {"path"}),
                       ("gradient_stops", {"stop"}), ("clips", {"clipPath"})):  # fmt: skip
        if tag in name:
            add(counts, kind)
    transforms += attributes(tag, dict(element.attrib), counts, ids, refs)
    add(counts, "transform_depth", transforms, peak=True)
    drawn, offset = False, -1.0
    for child in element:
        if tag == "svg":
            if local(child.tag) != "defs":
                drawn = True
            elif drawn:
                raise Outside("defs after drawn content")
        walk(child, depth + 1, transforms, tag, counts, ids, refs)
        if tag in GRADIENTS:
            value = child.attrib["offset"].strip()
            value = float(value[:-1]) / 100 if value.endswith("%") else float(value)
            if value < offset:
                raise Outside("gradient stops out of order")
            offset = value


def attributes(tag, attrs, counts, ids, refs):
    """Check the attributes of one element. Returns the number of its transforms."""
    allowed = ATTRS[tag] | (set() if tag in STRUCTURE else COMMON)
    for name in attrs:  # a name with a namespace or a prefix is not in `allowed`
        if name.lower().startswith("on") or name in {"style", "href"} or name not in allowed:
            raise Outside(f"the attribute {name} on {tag}")
    identifier = attrs.get("id")
    if identifier is not None:
        if not IDENT.fullmatch(identifier) or identifier in ids:
            raise Outside("an id that is not a unique plain name")
        ids[identifier] = tag
    for name in ("opacity", "fill-opacity", "stroke-opacity", "stop-opacity"):
        if name in attrs:
            number(attrs[name], name, 0.0, 1.0)
    if "stroke-width" in attrs:
        number(attrs["stroke-width"], "stroke-width", 0.0, 64.0)
    for name in ("fill", "stroke", "stop-color"):
        if name in attrs:
            paint(attrs[name], name, refs, identifier or tag, name != "stop-color")
    if "clip-path" in attrs:
        match = URL.fullmatch(attrs["clip-path"].strip())
        if not match:
            raise Outside("clip-path that is not url(#id)")
        refs.append((identifier or tag, "clip-path", match.group(1)))
    for name, (default, values) in CHOICES.items():
        if attrs.get(name, default) not in values:
            raise Outside(f"the {name} {attrs[name]!r}")
    found = sum(transform(attrs[n], n) for n in ("transform", "gradientTransform") if n in attrs)
    if tag == "svg":
        if "viewBox" in attrs:
            box = numbers(attrs["viewBox"], "viewBox")
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                raise Outside("a viewBox that is not x y width height, with sizes above 0")
        for name in ("width", "height"):
            if name in attrs and number(attrs[name], name, 0.0) == 0:
                raise Outside(f"{name} 0")
    elif tag in PAINTABLES:
        geometry(tag, attrs, counts)
    elif tag in GRADIENTS:
        for name in ATTRS[tag] - {"id", "gradientUnits", "gradientTransform", "spreadMethod"}:
            if name in attrs:
                value = attrs[name].strip()
                if value.endswith("%"):
                    number(value[:-1], name, -100.0, 200.0)
                else:
                    number(value, name, 0.0 if name in {"r", "fr"} else LOW)
    elif tag == "stop":
        if "offset" not in attrs:
            raise Outside("stop without offset")
        value = attrs["offset"].strip()
        if value.endswith("%"):
            number(value[:-1], "offset", 0.0, 100.0)
        else:
            number(value, "offset", 0.0, 1.0)
    return found


def geometry(tag, attrs, counts):
    signed = {"rect": ("x", "y"), "circle": ("cx", "cy"), "ellipse": ("cx", "cy")}.get(tag, ())
    for name in signed:
        if name in attrs:
            number(attrs[name], name)
    if tag == "rect":
        for name in ("width", "height", "rx", "ry"):
            if name in attrs:
                number(attrs[name], name, 0.0)
        if "width" not in attrs or "height" not in attrs:
            raise Outside("rect without width or height")
    elif tag in ("circle", "ellipse"):
        for name in ("r",) if tag == "circle" else ("rx", "ry"):
            if name not in attrs or number(attrs[name], name, 0.0) == 0:
                raise Outside(f"{tag} without a {name} above 0")
    elif tag == "polygon":
        points = numbers(attrs.get("points", ""), "points")
        if len(points) < 6 or len(points) % 2:
            raise Outside("polygon with less than three points")
        add(counts, "vertices", len(points) // 2)
    elif tag == "path":
        if "d" not in attrs:
            raise Outside("path without d")
        segments, vertices = path(attrs["d"])
        add(counts, "path_segments", segments)
        add(counts, "vertices", vertices)


def number(value, label, low=LOW, high=HIGH):
    if not NUMBER.fullmatch(value.strip()):
        raise Outside(f"{label} is not a number")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise Outside(f"{label} is outside [{low:g}, {high:g}]")
    return result


def numbers(value, label):
    value = value.strip()
    return [number(piece, label) for piece in re.split(r"[\s,]+", value)] if value else []


def paint(value, label, refs, owner, reference=True):
    value = value.strip()
    if value.lower() in COLORS or HEX.fullmatch(value):
        return
    if rgb := RGB.fullmatch(value):
        channels = rgb.groups()
        if value.startswith("rgba") != (channels[3] is not None):
            raise Outside(f"the {label} {value}")
        for index, channel in enumerate(channels):
            if channel is not None:
                top = 100.0 if channel.endswith("%") else 1.0 if index == 3 else 255.0
                number(channel.rstrip("%"), label, 0.0, top)
        return
    if reference and (match := URL.fullmatch(value)):
        refs.append((owner, label, match.group(1)))
        return
    raise Outside(f"the {label} {value}")


def transform(value, label):
    """The number of transforms in a transform list."""
    position = count = 0
    for match in TRANSFORM.finditer(value):
        if value[position : match.start()].strip(" \t\r\n,"):
            raise Outside(f"a malformed {label}")
        name, arguments = match.groups()
        if name not in ARITY:
            raise Outside(f"the transform {name}")
        values = numbers(arguments, label)
        low, high = ARITY[name]
        if not low <= len(values) <= high or (name == "rotate" and len(values) == 2):
            raise Outside(f"{len(values)} arguments of {name}")
        if name == "scale" and not all(1 / 16 <= v <= 16 for v in values):
            raise Outside("a scale outside [1/16, 16]")
        if name == "rotate" and not -360 <= values[0] <= 360:
            raise Outside("a rotation outside [-360, 360]")
        count += 1
        position = match.end()
    if not count or value[position:].strip(" \t\r\n,"):
        raise Outside(f"a malformed {label}")
    return count


def path(value):
    """(segments, vertices) of path data."""
    tokens, position = [], 0
    for match in TOKEN.finditer(value):
        if match.start() != position:
            raise Outside("path data outside M L H V C Q Z and numbers")
        if match.lastgroup == "command":
            tokens.append(match.group())
        elif match.lastgroup == "number":
            tokens.append(number(match.group(), "a path coordinate"))
        position = match.end()
    if position != len(value) or not tokens:
        raise Outside("path data outside M L H V C Q Z and numbers")
    index, command, segments, vertices, moved = 0, None, 0, 0, False
    while index < len(tokens):
        if isinstance(tokens[index], str):
            command = tokens[index]
            index += 1
            if command == "Z":
                if not moved:
                    raise Outside("path data that does not start with M")
                segments += 1
                command = None
                continue
        if command is None:
            raise Outside("a path number without a command")
        if not moved and command != "M":
            raise Outside("path data that does not start with M")
        size, points = PATH_ARITY[command]
        arguments = tokens[index : index + size]
        if len(arguments) < size or any(isinstance(t, str) for t in arguments):
            raise Outside(f"an incomplete {command} command")
        index += size
        segments += 1
        vertices += points
        if command == "M":
            moved, command = True, "L"
    return segments, vertices


# ---- the canonical form ----

SCALARS = {"x", "y", "width", "height", "rx", "ry", "cx", "cy", "r", "fx", "fy", "fr", "x1", "y1",
           "x2", "y2", "stroke-width", "opacity", "fill-opacity", "stroke-opacity",
           "stop-opacity"}  # fmt: skip


def canonical(svg):
    """The canonical form of a document of the dialect; Outside if it is not one. Element order
    stays, because it sets the order of painting."""
    root, _ = parse(svg)
    try:
        return serialize(root, root=True)
    except ValueError:  # for example "50 %": a space before the percent sign
        raise Outside("a number with no canonical form") from None


def serialize(element, root=False):
    tag = element.tag.split("}", 1)[-1]
    parts = [f"<{tag}"]
    if root and element.tag.startswith("{" + SVG + "}"):
        parts.append(f' xmlns="{SVG}"')
    pairs = [(n.split("}", 1)[-1], v) for n, v in element.attrib.items()]
    for name, value in sorted(pairs, key=lambda pair: pair[0]):
        spelled = html.escape(spelling(name, value), quote=True).replace("&#x27;", "&apos;")
        parts.append(f' {name}="{spelled}"')
    children = list(element)
    if not children:
        return "".join(parts) + "/>"
    return "".join(parts) + ">" + "".join(serialize(c) for c in children) + f"</{tag}>"


def spelling(name, value):
    stripped = value.strip()
    if name in SCALARS or (
        name == "offset" and (stripped[-1:] == "%" or NUMBER.fullmatch(stripped))
    ):
        return scalar(value)
    if name in ("viewBox", "points"):
        return " ".join(short(float(p)) for p in re.split(r"[\s,]+", stripped) if p)
    if name == "d":
        return " ".join(t.group() if t.lastgroup == "command" else short(float(t.group()))
                        for t in TOKEN.finditer(value) if t.lastgroup != "separator")  # fmt: skip
    if name in ("transform", "gradientTransform"):
        return " ".join(f"{n}({spelling('points', a)})" for n, a in TRANSFORM.findall(value))
    if name in ("fill", "stroke", "stop-color"):
        if stripped.lower() in COLORS or HEX.fullmatch(stripped):
            return stripped.lower()
        if match := URL.fullmatch(stripped):
            return f"url(#{match.group(1)})"
        if rgb := RGB.fullmatch(stripped):
            channels = [scalar(c) for c in rgb.groups() if c is not None]
            return f"{'rgba' if rgb.group(4) is not None else 'rgb'}({','.join(channels)})"
        return stripped
    if name == "clip-path":
        return f"url(#{URL.fullmatch(stripped).group(1)})"
    return stripped


def scalar(value):
    stripped = value.strip()
    if stripped.endswith("%") and NUMBER.fullmatch(stripped[:-1]):
        return short(float(stripped[:-1])) + "%"
    return short(float(stripped))


def short(value):
    """The shortest spelling of a number that reads back as the same float."""
    if value == 0:
        return "0"
    if value.is_integer():
        return str(int(value))
    text = repr(value).lower()
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}e{int(exponent)}"
    return text
