# Result files

Each run writes JSON files into this folder. A file records the configuration, the package versions, the hardware, the seed and the git commit of the code that produced it. The tables and figures are built from these files only.

## Commit ids recorded before 14 Dec 2026

On 14 Dec 2026 the commit messages of this repository were rewritten. No file changed, but every commit got a new id. Result files written before that date record the old id. The table gives the commit with the same content in the current history.

| Recorded id | Id in the current history | Commit |
|---|---|---|
| `5f1715d5c6346c9255467b8a169d6ae2c0e6359e` | `d0e4fa8c43efa6ec2096cc4fb391e0e12d412418` | Add repository skeleton, Mission 1 rules and environment check |
| `9a3f4b3c03e665434b0d18f9e906de298455bac6` | `c95ca4211aa24e4d11a5e5abe19b6f1353145a50` | Add the four-class dataset build |
| `e7bc45a87f1ec96117caa323f6a72807b400e08f` | `08fad24389ba69d9788c8c3ec496513266cb84ec` | Add resumable training and the baseline notebook |
| `6ab9ad5e24680cd22b053e269e0e98357caa015a` | `4892eb8308e3aa0278833ab3aaf81a6f509744fa` | Fix the detection limit for all accuracy measurements |
| `3b3f576a3a07926386bb0e395a45e5e7d2a031f2` | `fc4333da1ae85fb2d7e446edb0f9f9464ec3e95b` | Train 60 epochs at 960 px and add the Kaggle environment record |
| `d9ff2a5f067abe83ab15dde3166613734c247490` | `65428fa1779c1824c04cf108e5e3661215b90af4` | Add knowledge distillation and notebook 03 |
| `ae558ffa0fa943c01a3a8766a5bae8cd4394acd1` | `390848357598fc39bbd1f01e0e11bc9bb3e0f9d7` | Add channel pruning with Torch-Pruning |

The environment record `env/kaggle.json` was written with `6ab9ad5`, the three baseline runs with `3b3f576` and the distillation run with `d9ff2a5`.
