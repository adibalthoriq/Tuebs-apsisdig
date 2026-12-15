# Analisis Log Sintesis & Perbandingan FPGA vs. ASIC

## 1. Perbandingan Target Implementasi (FPGA vs. Sky130 ASIC)
| Parameter | Target FPGA (Artix-7 / Nexys A7) | Target ASIC (SkyWater 130nm `sky130A`) |
| :--- | :--- | :--- |
| **Alur Desain** | Vivado RTL-to-Bitstream | LibreLane RTL-to-GDSII |
| **Periode Clock Target** | 45.0 ns (~22,22 MHz) | 45.0 ns (~22,22 MHz) |
| **Arsitektur** | INT8 Constant-Weight + Zero-Skipping | INT8 Constant-Weight + 3-Stage Pipelined Zero-Skipping |
| **Akurasi Verifikasi** | 20 / 20 Sampel (100% Match) | 20 / 20 Sampel (100% Match) |
| **Optimasi Daya** | Clock/Operand Gating pada MAC | Input & Activation Zero-Skipping (-46,5% daya total) |
| **Sign-Off Fisik** | Timing Closure & Bitstream | Antenna Passed, LVS Passed (0 err), DRC Passed (0 err) |

## 2. Analisis Log & Timing Closure
- Pemecahan jalur kritis konvolusi dan lapisan *Fully Connected* menjadi *3-stage pipeline* berhasil memenuhi batasan waktu `CLOCK_PERIOD = 45.0 ns` di seluruh sudut PVT (`tt_025C_1v80`, `ff_n40C_1v95`, dan `ss_100C_1v60`).
- Penyesuaian `FP_CORE_UTIL = 18` dan `PL_TARGET_DENSITY_PCT = 25` menghilangkan kemacetan jalur (*routing congestion*) sehingga *detailed routing* konvergen dengan 0 pelanggaran DRC.
