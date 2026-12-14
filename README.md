# Tiny-CNN ASIC Implementation with Zero-Skipping (SkyWater 130nm)

Implementasi akselerator inferensi **Tiny-CNN INT8 Constant-Weight** pada teknologi proses **SkyWater 130nm (`sky130A`)** menggunakan alur open-source RTL-to-GDSII **LibreLane**. Desain menerapkan **Input Zero-Skipping** pada lapisan Conv2D dan **Activation Zero-Skipping** pada lapisan Fully Connected (FC) dengan arsitektur *3-stage pipelined* pada `CLOCK_PERIOD = 45.0 ns` (~22,2 MHz).

## Informasi Proyek
- **Perancang:** Ridho Ramadani Saputra
- **Run Sign-Off:** `RUN_2026-12-14_20-52-36`
- **Akurasi Fungsional:** 20 / 20 sampel uji cocok 100% dengan model referensi Python INT8.
- **Status Manufaktur:** Antenna Passed, LVS Passed (0 error), DRC Passed (0 error).

## Struktur Direktori
- `01_rtl_code/` : Kode sumber Verilog (`tiny_cnn_top.v`, `weights_const.vh`) dan konfigurasi sintesis (`config.json`).
- `02_simulasi/` : *Testbench* (`tb_tiny_cnn.v`), vektor uji (`test_vectors.hex`), dan hasil verifikasi fungsional (`hasil_verifikasi_rtl.txt`).
- `03_librelane_final/` : Keluaran fisik akhir meliputi tata letak `tiny_cnn_top.gds`, gate-level netlist `tiny_cnn_top.nl.v`, `tiny_cnn_top.def`, dan ringkasan `metrics.json`.
- `04_reports/` : Laporan analisis waktu (STA), daya, DRC, dan LVS.

## Cara Menjalankan Ulang
1. **Simulasi RTL (`Icarus Verilog`):**
   ```bash
   iverilog -I 01_rtl_code -o sim.vvp 01_rtl_code/tiny_cnn_top.v 02_simulasi/tb_tiny_cnn.v
   vvp sim.vvp
   ```
2. **Sintesis & Implementasi Fisik (`LibreLane`):**
   ```bash
   cd 01_rtl_code
   librelane config.json
   ```
