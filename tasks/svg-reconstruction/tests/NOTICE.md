# Notice: the icons of items.jsonl

The pictures of the kinds "tabler", "openmoji", "twemoji" and "composite" are adaptations of icons of three public
sets. Each starts from the icon converted to the SVG dialect of vector/dialect.py (shapes with transforms applied,
arcs as cubic curves, coordinates rounded to 0.1), then the task's build recolours it, turns, scales and moves it, and may put it on a badge or a background; a "composite"
picture holds two such icons of two sets. The fields "sources" and "files" name the icons; "draw" records the change.

| Kind | Icon set and source | Commit | Licence |
|---|---|---|---|
| openmoji | OpenMoji; github.com/hfg-gmuend/openmoji | aeb8bb3a59e2de39c754ac79180c8131c906acea | CC BY-SA 4.0: openmoji.txt (licences/ of the workspace); the adapted pictures are shared under CC BY-SA 4.0 too |
| tabler | Tabler Icons, Copyright (c) 2020-2026 Paweł Kuna; github.com/tabler/tabler-icons | 55f87a73f45cf1d9eaf16d7da705065483a9e4f9 | MIT: tabler-icons.txt (licences/ of the workspace) |
| twemoji | Twemoji, Copyright (c) 2014–2021 Twitter, Copyright (c) 2022–present Jason Sofonia & Justine De Caires; github.com/jdecked/twemoji | b6b55fef1e8636b540a6d016a4729ca8cdf2e60b | Graphics: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/legalcode |

Attribution of OpenMoji, as the project asks: All emojis designed by OpenMoji – the open-source emoji and icon
project. License: CC BY-SA 4.0.

The pictures use no Simple Icons, no flag-icons, none of the 73 Twemoji flags and none of the 30 brand-* icons of Tabler Icons:
no brand mark, no GPL, non-commercial or custom-licence icon is left.

resvg.txt (licences/ of the workspace) gives the licence of resvg 0.48.0 and of each Rust crate in its build.
