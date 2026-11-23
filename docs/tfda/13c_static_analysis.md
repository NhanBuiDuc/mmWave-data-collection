# 13c Static security analysis (generated, radarpipe 0.3.6)

Static security check of the source tree (standard library only, no third-party scanner).

Walks the syntax tree of every module and reports constructs that cybersecurity reviews of
medical-device software look for. It complements, and does not replace, a known-vulnerability
scan of the SBOM components and a penetration test (docs/tfda/15_gap_analysis.md, G-9).

## src/

Static security check (`radarpipe.regulatory.static_check`, rules S01 to S09): 70 files, 0 open finding(s), 0 accepted with a recorded reason.


## scripts/

Static security check (`radarpipe.regulatory.static_check`, rules S01 to S09): 5 files, 0 open finding(s), 0 accepted with a recorded reason.


## Code quality (src/radarpipe)

Static code-quality check of the source tree (standard library only).

Keeps the code base free of what accumulates when algorithms are tried and replaced: imports
nothing uses, functions nothing calls, and the same function body written twice. The test suite
fails on an open finding, so the rules hold for every later change.

Static quality check (`radarpipe.regulatory.quality_check`, rules Q01 to Q03: unused imports, unreferenced code, duplicated function bodies): 70 files, 0 open finding(s), 0 accepted with a recorded reason.


Deliberate re-exports (accepted Q01 findings) are not listed.

Still open (G-9): known-vulnerability scan of the SBOM components against the NVD, penetration test of the release.
