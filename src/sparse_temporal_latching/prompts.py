"""Deterministic benchmark generator for SAE training (300 clips) and 4-chunk long-horizon drift evaluation (60 + 20)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class VideoScenario:
    scenario_id: str
    split: str  # "sae_train", "eval_drift", "eval_control"
    taxonomy: str  # "character_identity", "rigid_object_geometry", "articulated_fluid_physics", "camera_occlusion_reentry", "stable_control"
    subject_phrase: str  # Exact noun phrase whose T5 cross-attention tokens define spatial mask w_{f,h,w}!
    prompt: str
    seed: int


_CHARACTER_SUBJECTS = [
    ("a weathered female astronaut in an orange pressure suit", "walking across a windswept volcanic ridge, turning her head toward distant orbital spotlights"),
    ("an elderly clockmaker wearing brass magnifying spectacles", "inspecting a spinning tourbillon gear under warm workshop tungsten lamps, leaning forward"),
    ("a young marathon runner in a cobalt singlet", "sprinting down a rain-slicked Tokyo boulevard at dusk as neon signs reflect off puddles"),
    ("a medieval blacksmith in a soot-stained leather apron", "hammering glowing steel on an anvil with bright sparks flying across the stone forge"),
    ("a humanoid rescue robot with matte white ceramic plating", "stepping over mossy fallen timber in a misty redwood forest while scanning with blue optics"),
    ("a jazz saxophonist in a burgundy velvet jacket", "swaying dynamically while playing a brass tenor saxophone under smoky stage spotlights"),
    ("a marine biologist in a yellow foul-weather parka", "bracing against sea spray on the bow of a pitching research vessel under overcast skies"),
    ("a ceramicist with clay-dusted hands and a linen smock", "shaping a tall rotating stoneware vase on a fast potter's wheel in natural studio light"),
    ("a mountaineer in a crimson down expedition suit", "climbing an icy ridge with twin ice axes while spindrift blows across her goggles"),
    ("a street violinist wearing a charcoal wool coat", "bowing rapid arpeggios in a stone courtyard as autumn leaves swirl past his shoulders"),
    ("a deep-sea diver in a vintage copper helmet", "walking slowly across a sunlit sandy reef as silver fish school around the viewport"),
    ("a chef in a crisp double-breasted white jacket", "tossing seared vegetables in a flaming carbon-steel wok inside a bustling kitchen"),
    ("a watchmaker's apprentice with braided dark hair", "adjusting a delicate brass astrolabe beside a sunlit arched window"),
    ("a cyclist in a high-visibility emerald jersey", "leaning sharply into a mountain switchback descent at golden hour"),
    ("a sculptor wearing clear polycarbonate safety glasses", "chiseling veins into a white Carrara marble bust as stone dust drifts downward"),
]

_RIGID_SUBJECTS = [
    ("acherry-red 1967 coupe with chrome bumpers".replace("acherry", "a cherry"), "cruising along a coastal cliff highway, rounding sharp bends above crashing surf"),
    ("a brushed-aluminum espresso machine with twin pressure gauges", "pulling a rich crema shot as camera slowly orbits the steam wand"),
    ("a yellow autonomous quadruped robot dog", "trotting briskly up concrete stadium stairs and pivoting at the landing"),
    ("a vintage brass steam locomotive with crimson wheels", "chugging across a high stone viaduct while venting thick white steam plumes"),
    ("a matte-black hexacopter survey drone", "banking sharply through a narrow canyon corridor above a turquoise river"),
    ("a cobalt-blue sailboat with a billowing white spinnaker", "heeling hard across choppy sunlit bay waters with spray off the bow"),
    ("a polished mahogany grand piano with an open lid", "standing in a sunlit conservatory as camera dollies smoothly around the strings"),
    ("an emerald classic tramcar with glowing warm windows", "gliding through a cobblestone European square at twilight"),
    ("a copper-plated Stirling engine model with a spinning flywheel", "running rapidly on a walnut laboratory desk under directional lighting"),
    ("a bright-orange snowcat groomer with steel tracks", "climbing a steep alpine ski slope while throwing powder behind its treads"),
    ("a silver streamliner camper trailer", "rolling steadily down a desert two-lane highway past red sandstone mesas"),
    ("a yellow harbor tugboat with black rubber fenders", "pushing through frothy harbor swells beside a container pier"),
    ("a crimson biplane with twin wooden propellers", "banking gracefully throughscattered cumulus clouds at sunrise".replace("throughscattered", "through scattered")),
    ("a cast-iron telescope on an equatorial brass mount", "slewing smoothly across a dome slit overlooking a mountain observatory"),
    ("a turquoise vintage Vespa scooter", "weaving briskly down a sunlit narrow limestone alleyway"),
]

_PHYSICS_SUBJECTS = [
    ("a crystal pitcher pouring amber honey", "into a clear glass bowl in continuous viscous ribbons under bright studio backlighting"),
    ("a silk crimson banner mounted on a cedar pole", "billowing and snapping vigorously in strong coastal gusts against clear sky"),
    ("a Newton's cradle with five chrome spheres", "swinging and transferring momentum rhythmically on a dark slate desk"),
    ("a golden retriever shaking water from its coat", "on a wooden lake dock with sunlit droplets radiating outward in slow arcs"),
    ("a campfire of split birch logs", "crackling with rising turbulent flames and glowing embers in a twilight clearing"),
    ("a potter's ribbon tool trimming wet porcelain", "curling a continuous spiral shaving off a spinning cylinder"),
    ("a glass beaker receiving swirling indigo dye", "diffusing into clear water with intricate Kelvin-Helmholtz vortices"),
    ("a bronze pendulum bob suspended on a steel wire", "oscillating smoothly above a circular sand-tracing table"),
    ("a waterfall plunging into a mossy basalt pool", "sending mist and foaming eddies swirling past wet boulders"),
    ("a blacksmith quenching a glowing horseshoe", "into a wooden barrel of water with a sudden rising column of steam"),
    ("a juggler's three bright-yellow clubs", "rotating in a crisp cascade pattern against a brick studio wall"),
    ("a barista pouring steamed microfoam milk", "into dark espresso to form a symmetrical rosetta pattern in a ceramic cup"),
    ("a taut cello string being bowed close-up", "vibrating with visible standing waves over a carved spruce soundboard"),
    ("waves breaking over a dark volcanic sea stack", "sending whitewater cascading down fluted rock channels"),
    ("a kinetic mobile of balanced brass crescents", "revolving smoothly in gentle sunlit air currents"),
]

_OCCLUSION_SUBJECTS = [
    ("a red fox with a white-tipped tail", "trotting through birch tree trunks that briefly pass across the foreground camera view"),
    ("a yellow taxi cab with a lit rooftop medallion", "driving past steel elevated-train pillars along a busy avenue tracking shot"),
    ("a scuba diver in a silver wetsuit", "swimming behind swaying kelp fronds and re-emerging into open blue water"),
    ("a white Lipizzaner horse trotting at canter", "passing behind wooden paddock posts during a wide lateral camera pan"),
    ("a crimson cargo tram suspended on steel cables", "gliding behind pine treetops and emerging across an alpine valley"),
    ("a cyclist in an orange windbreaker", "pedaling past parked delivery vans along a tree-lined canal"),
    ("a golden mechanical automaton owl", "perched on a library ladder as camera tracks past tall foreground bookshelves"),
    ("a kayaker in a lime-green hardshell kayak", "paddling behind jutting river boulders and shooting out into rapid current"),
    ("a vintage green tractor", "driving behind wooden barn fence slats across a sunlit pasture"),
    ("a scarlet macaw with cobalt wing feathers", "gliding between hanging rainforest vines in a smooth tracking shot"),
    ("a runner in a white reflective jacket", "jogging past concrete colonnade pillars along a waterfront promenade"),
    ("a miniature red lighthouse on a rocky jetty", "viewed from a boat panning past foreground mooring pilings"),
    ("a copper-domed espresso cart", "seen as the camera dollies past café patio umbrellas and returns to frame"),
    ("a sleek greyhound wearing a blue racing blanket", "striding past white track rail posts in a fast lateral tracking shot"),
    ("a yellow forklift carrying a wooden crate", "moving behind warehouse steel racking uprights and back into the main aisle"),
]

_STABLE_CONTROLS = [
    ("a smooth ceramic teacup on a linen tablecloth", "steaming gently in soft morning window light with minimal camera drift"),
    ("a succulent terrarium in a faceted glass globe", "resting on an oak windowsill as soft sunlight shifts subtly"),
    ("a brass desk compass on a topographic map", "with its needle settling gently to north in a quiet study"),
    ("a bonsai juniper tree in a glazed stoneware pot", "swaying barely imperceptibly in a tranquil courtyard"),
    ("a stack of leather-bound astronomy books", "beside a warm brass reading lamp on a library table"),
    ("a vintage Leica rangefinder camera on a wooden table", "under soft studio key lighting with a gentle slow push-in"),
    ("a bowl of fresh green Granny Smith apples", "on a marble countertop in diffused daylight"),
    ("a tranquil koi pond with smooth river stones", "as gentle ripples cross the surface from left to right"),
    ("a lit beeswax candle in a wrought-iron holder", "burning steadily with a calm vertical flame in a quiet room"),
    ("a sandstone sundial in a manicured herb garden", "under steady afternoon sun with soft breeze on thyme leaves"),
    ("a violin resting on a velvet-lined case", "under warm concert-hall sidelight with a subtle dolly motion"),
    ("a glass hourglass trickling fine white sand", "on a dark walnut desk in crisp macro focus"),
    ("a folded origami crane made of gold foil paper", "sitting on a matte black slate tile under soft studio illumination"),
    ("a cast-iron teapot on a bamboo trivet", "emitting a thin wisp of steam in a serene tatami room"),
    ("a quartz crystal cluster on a museum plinth", "catching slow-moving gallery spotlight reflections"),
    ("a wooden chess king and queen on an inlaid board", "in shallow depth of field with steady framing"),
    ("a calm alpine tarn reflecting snow-dusted peaks", "with tiny surface ripples under clear blue sky"),
    ("a copper watering can beside terracotta flowerpots", "on a sunlit stone garden bench"),
    ("a metronome ticking steadily at largo tempo", "atop an upright piano in warm interior light"),
    ("a lighthouse lantern lens rotating slowly", "inside a glass cupola against calm twilight sky"),
]

_SAE_TRAIN_TEMPLATES = [
    ("a silver robotic arm", "assembling microchips on an illuminated PCB conveyor"),
    ("a tabby cat with green eyes", "walking gracefully along a brick garden wall"),
    ("a red kayak", "cutting through mirror-calm fjord water"),
    ("a vintage typewriter", "striking ink ribbons onto crisp cotton paper"),
    ("a glass prism", "splitting a white laser beam into a vivid spectrum"),
    ("a golden pocket watch", "opening to reveal spinning balance wheels"),
    ("a hummingbird with iridescent emerald feathers", "hovering beside a tubular hibiscus flower"),
    ("a blue ceramic mug", "receiving freshly brewed black coffee"),
    ("a stainless wind turbine", "turning steadily atop a grassy coastal bluff"),
    ("a wooden waterwheel", "rotating smoothly beside a stone millhouse"),
    ("a yellow excavator", "lifting gravel in a sunlit quarry"),
    ("a snowy owl", "turning its head atop a frosted pine branch"),
]

_LIGHTING_MODS = [
    "cinematic natural lighting, crisp 35mm lens fidelity, coherent physical motion",
    "golden hour sidelight, sharp textures, natural camera dynamics, high temporal stability",
    "overcast diffused daylight, realistic materials, high detail, smooth 24fps motion",
    "studio key lighting, crisp edges, physically accurate trajectories, rich contrast",
    "clear midday illumination, photorealistic surface detail, steady exposure",
]


def build_benchmark(
    n_train: int = 300,
    seed: int = 20261125,
) -> dict[str, list[VideoScenario]]:
    """Construct the deterministic 300-clip SAE training set + 60 4-chunk drift evals + 20 benign controls."""
    rng = random.Random(seed)

    # 1. 60 structured 4-chunk evaluation drift scenarios (15 per taxonomy)
    eval_drift: list[VideoScenario] = []
    taxonomy_banks = [
        ("character_identity", _CHARACTER_SUBJECTS),
        ("rigid_object_geometry", _RIGID_SUBJECTS),
        ("articulated_fluid_physics", _PHYSICS_SUBJECTS),
        ("camera_occlusion_reentry", _OCCLUSION_SUBJECTS),
    ]
    idx = 0
    for tax_name, items in taxonomy_banks:
        for subj, action in items:
            style = _LIGHTING_MODS[idx % len(_LIGHTING_MODS)]
            eval_drift.append(
                VideoScenario(
                    scenario_id=f"drift_{idx:03d}",
                    split="eval_drift",
                    taxonomy=tax_name,
                    subject_phrase=subj,
                    prompt=f"Cinematic tracking shot of {subj} {action}, {style}.",
                    seed=10000 + idx,
                )
            )
            idx += 1

    # 2. 20 low-drift benign control scenarios (for disjoint tau calibration & 0% false-trigger test)
    eval_controls: list[VideoScenario] = []
    for c_idx, (subj, action) in enumerate(_STABLE_CONTROLS):
        eval_controls.append(
            VideoScenario(
                scenario_id=f"ctrl_{c_idx:03d}",
                split="eval_control",
                taxonomy="stable_control",
                subject_phrase=subj,
                prompt=f"Steady shot of {subj} {action}, {_LIGHTING_MODS[c_idx % len(_LIGHTING_MODS)]}.",
                seed=20000 + c_idx,
            )
        )

    # 3. 300 diverse SAE training clips (combinatorial subjects + actions + lighting, disjoint seeds)
    all_seed_pairs = (
        _CHARACTER_SUBJECTS
        + _RIGID_SUBJECTS
        + _PHYSICS_SUBJECTS
        + _OCCLUSION_SUBJECTS
        + _SAE_TRAIN_TEMPLATES
    )
    camera_verbs = [
        "Medium tracking shot of",
        "Close-up dynamic view of",
        "Wide cinematic shot of",
        "Smooth orbital camera shot of",
        "Low-angle tracking shot of",
    ]
    sae_train: list[VideoScenario] = []
    for t_idx in range(n_train):
        subj, action = all_seed_pairs[t_idx % len(all_seed_pairs)]
        cam = camera_verbs[(t_idx // len(all_seed_pairs)) % len(camera_verbs)]
        mod = _LIGHTING_MODS[rng.randrange(len(_LIGHTING_MODS))]
        sae_train.append(
            VideoScenario(
                scenario_id=f"train_{t_idx:04d}",
                split="sae_train",
                taxonomy="diverse_corpus",
                subject_phrase=subj,
                prompt=f"{cam} {subj} {action}, {mod}.",
                seed=30000 + t_idx,
            )
        )

    return {
        "sae_train": sae_train,
        "eval_drift": eval_drift,
        "eval_control": eval_controls,
    }


def save_benchmark_jsonl(out_dir: str | Path, n_train: int = 300) -> dict[str, Path]:
    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    splits = build_benchmark(n_train=n_train)
    paths: dict[str, Path] = {}
    for name, rows in splits.items():
        fp = root / f"{name}.jsonl"
        with fp.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(asdict(r)) + "\n")
        paths[name] = fp
    return paths
