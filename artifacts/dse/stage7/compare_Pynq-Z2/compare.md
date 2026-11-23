# INT8 vs mixed precision on Pynq-Z2: minimum resources at equal throughput

| min FPS | Uniform INT8 LUT | Mixed (conv4 INT4) LUT | LUT saving | Uniform INT8 BRAM | Mixed (conv4 INT4) BRAM | BRAM saving |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 7943 | 6872 | 13.5% | 57 | 53 | 7.0% |
| 100 | 9715 | 8589 | 11.6% | 60 | 56 | 6.7% |
| 500 | 16647 | 15191 | 8.7% | 73 | 69 | 5.5% |
| 1000 | 25812 | 23916 | 7.3% | 86 | 82 | 4.7% |
| 2000 | - | - | - | - | - | - |
| 5000 | - | - | - | - | - | - |

Max FPS within budget: Uniform INT8 1356, Mixed (conv4 INT4) 1356.
Accuracy (Stage 4B, FINN-ready models): INT8 77.10 %, mixed 76.54 %.
