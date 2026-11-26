# INT8 vs mixed precision on ZCU104: minimum resources at equal throughput

| min FPS | Uniform INT8 LUT | Mixed (conv4 INT4) LUT | LUT saving | Uniform INT8 BRAM | Mixed (conv4 INT4) BRAM | BRAM saving |
|---:|---:|---:|---:|---:|---:|---:|
| 21 | 7522 | 6451 | 14.2% | 57 | 53 | 7.0% |
| 100 | 9287 | 8161 | 12.1% | 60 | 56 | 6.7% |
| 500 | 16210 | 14754 | 9.0% | 73 | 69 | 5.5% |
| 1000 | 25335 | 23439 | 7.5% | 86 | 82 | 4.7% |
| 2000 | 43575 | 40799 | 6.4% | 103 | 99 | 3.9% |
| 5000 | 79969 | 75433 | 5.7% | 143 | 136 | 4.9% |

Max FPS within budget: Uniform INT8 10768, Mixed (conv4 INT4) 10768.
Accuracy (Stage 4B, FINN-ready models): INT8 77.10 %, mixed 76.54 %.
