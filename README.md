# Tiny-CNN ASIC Implementation with Zero-Skipping (SkyWater 130nm)

Implementasi akselerator inferensi **Tiny-CNN INT8 Constant-Weight** pada teknologi proses **SkyWater 130nm (`sky130A`)** menggunakan alur open-source RTL-to-GDSII **LibreLane**. Desain menerapkan **Input Zero-Skipping** pada lapisan Conv2D dan **Activation Zero-Skipping** pada lapisan Fully Connected (FC) dengan arsitektur *3-stage pipelined* pada `CLOCK_PERIOD = 45.0 ns` (~22,2 MHz).

## Informasi Proyek
- **Perancang:** Ridho Ramadani Saputra, Muhammad Adib Althoriq
- **Run Sign-Off:** `RUN_2026-12-14_20-52-36`
- **Akurasi Fungsional:** 20 / 20 sampel uji cocok 100% dengan model referensi Python INT8.
- **Status Manufaktur:** Antenna Passed, LVS Passed (0 error), DRC Passed (0 error).

## Struktur Direktori
- `src/` : Kode sumber RTL Verilog (`tiny_cnn_top.v`) dan parameter bobot konstan INT8 (`weights_const.vh`).
- `tb/` : *Testbench* verifikasi fungsional (`tb_tiny_cnn.v`), vektor uji (`test_vectors.hex`), dan keluaran *waveform* (`dump.vcd`).
- `fpga/` : *Top-level wrapper* (`fpga_top_wrapper.v`) dan *timing constraint* (`constraints.xdc`) untuk papan evaluasi FPGA Artix-7 (Nexys A7 / Basys 3).
- `librelane/` : Konfigurasi alur ASIC (`config.json`), ringkasan metrik sign-off (`metrics.json`), keluaran fisik akhir (`tiny_cnn_top.gds`, `tiny_cnn_top.def`, `tiny_cnn_top.nl.v`), serta direktori log (`reports/`).
- `docs/` : Dokumentasi analisis perbandingan implementasi FPGA vs. ASIC (`FPGA_vs_ASIC_Analysis.md`).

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
