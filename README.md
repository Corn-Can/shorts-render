# shorts-render

Procedural 3D animations made entirely with code: Blender (EEVEE) scenes and synthesized sound.

`jobs.json` lists the animations to build. The workflow renders each one in parallel segments on CPU runners
(software OpenGL), joins the frames, adds captions and sound, and publishes the result as a short-lived release.
