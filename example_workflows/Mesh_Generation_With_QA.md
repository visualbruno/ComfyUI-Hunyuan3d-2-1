# Optional geometry QA before UV wrapping

Load `Mesh_Generation_With_QA.json` after installing this wrapper and the optional
[ComfyUI Mesh Repair](https://github.com/alphadl/ComfyUI-MeshRepair) node pack.
Select your own input image and installed shape/VAE checkpoints. The example
uses the wrapper's normal shape-generation dependencies; it does not install or
download anything automatically.

The generated shape passes through the existing postprocess node, then Mesh
Repair Inspect, an evidence gate, UV wrapping and export. Inspect leaves the
input unchanged. It checks the mesh presented after postprocessing; it does not
retroactively validate changes made by the generator or the existing postprocess
node. You can also connect Gate's `trimesh` output to the corresponding UV/paint
stage in your own full texture workflow.

Save Report is connected before Gate so that a blocked run still has JSON
evidence in `output/meshrepair/`. A second report node records a permitted gate
decision, including any manual review note. The report lists topology checks,
intersection-search coverage, constraints, fingerprints and review reasons.

| Verdict | Gate behavior |
| --- | --- |
| `ready` | Continue with the verified triangle geometry. |
| `needs_review` | Stop unless the user explicitly enables the override and provides a review note. The status remains `needs_review`. |
| `failed` | Stop; manual override cannot turn a failed check into a pass. |

The default contract requires closed geometry. Set `require_closed` to `false`
for an intentionally open surface, or add known component/genus/dimension
requirements. Meshes with many triangles can exhaust the bounded intersection
search and remain `needs_review`. The result is evidence for the declared
geometry checks, not a printability, material, texture or manufacturing certificate.

## Optional cleanup

The example does not apply Mesh Repair cleanup automatically. To request its
exact duplicate/degenerate cleanup and/or face orientation, replace Inspect
with **Geometry Cleanup**; it has the same output sockets. This node preserves
its input and returns a candidate copy with new evidence. It does not fill holes,
remove components, infer cavity intent or transfer appearance attributes.
It rejects meshes containing UVs, textures, colors or custom vertex/face
attributes, so it must stay before UV wrapping and texturing.

## API prompt and validation

`Mesh_Generation_With_QA_api.json` is the matching API-format prompt. Configure
its image and checkpoint names before submitting it to your own ComfyUI server.
No prompt is submitted automatically by these examples.

The workflow was checked against the registered names and sockets at wrapper
commit `b93761b8c1d48e92d58280fe286d023603df71f7`, including the
`Hy3D21MeshGenerator` name and the export node's three outputs. It does not need
the optional Meshlib decimator.

From the root of a sibling checkout of ComfyUI Mesh Repair, run the validator
on this wrapper's files directly. The pack's standalone validator reads its
own copies by default.

```sh
python - <<'PY'
import json
from pathlib import Path
from examples.validate_workflows import node_contracts, validate_ui, validate_prompt

wrapper = Path("../ComfyUI-Hunyuan3d-2-1")
workflows = wrapper / "example_workflows"
contracts = node_contracts(wrapper / "nodes.py")
validate_ui(json.loads((workflows / "Mesh_Generation_With_QA.json").read_text()), contracts)
validate_prompt(json.loads((workflows / "Mesh_Generation_With_QA_api.json").read_text()), contracts)
print("Wrapper workflow and API prompt match the node contracts")
PY
python -m unittest discover -s tests -v
python examples/run_geometry_demo.py --output demo-output
```

The structural validator checks node names, required API inputs, socket types
and reciprocal links without loading GPU dependencies. The model-free demo
executes real Mesh Repair nodes on a defective box and checks an exported mesh
after reopening it. These checks do **not** run Hunyuan inference, UV wrapping,
the ComfyUI frontend or CUDA kernels. A complete Hunyuan run still needs its
configured model environment.
