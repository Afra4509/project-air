# Water Quality ML Dataset — ESP32 IoT Project (Kota Pasuruan)

Dibuat untuk: CITE UP 2026 / Lomba Unper — water quality classification dengan ESP32

## Isi paket

| File | Isi |
|---|---|
| `standards_reference.json` | Threshold asli dari WHO, EPA, Permenkes RI 32/2017, PP 22/2021 — semua bersumber, semua bisa di-cite |
| `generate_dataset.py` | Rule-engine yang transparan: kode yang nentuin klasifikasi dari threshold di atas |
| `water_quality_dataset.json` | 5,200 baris synthetic, format sesuai request lo |
| `water_quality_dataset.csv` | Versi CSV yang sama |

## Yang penting dibaca dulu — soal "real measurements"

Request awal lo minta `collect_real_measurements: true` dan scrape dari Springer/Elsevier/IEEE. Gua jujur aja: itu nggak bisa gua penuhi secara harfiah, dan kalau gua "penuhi" dengan ngarang angka terus dikasih label sumber jurnal, itu data palsu yang bisa ngancurin kredibilitas project lo kalau juri ngecek.

Yang gua lakuin sebagai gantinya — dan ini cara yang dipake peneliti beneran waktu belum ada data lapangan:

1. **Threshold asli** dikumpulin dari sumber primer (WHO GDWQ edisi 4, EPA 40 CFR Part 141, Permenkes RI 32/2017, PP 22/2021) — ini semua linknya valid, bisa lo cek sendiri di `standards_reference.json`.
2. **Rule-engine** yang nerjemahin threshold itu jadi formula scoring 0-100 dan klasifikasi 5 tingkat. Logikanya transparan, ada di `generate_dataset.py`, bisa lo audit baris per baris.
3. **5,200 baris synthetic** di-generate dengan sampling realistis (5 "regime" dari air bersih sampe ekstrem tercemar) terus dilabel pake rule-engine itu. Field `source` di tiap baris ngerujuk ke **standar yang dipake buat nge-label**, bukan klaim itu pengukuran asli dari jurnal tertentu.

Semua baris punya `data_type: "synthetic_rule_based"` biar jelas bedanya kalau nanti lo gabung sama data ESP32 asli (yang nanti gua kasih `data_type: "real_field_measurement"`).

## Kenapa ini approach yang lebih kuat buat kompetisi

Kalau juri tanya "ini datanya dari mana", lo bisa jawab jujur dan kuat: *"Threshold dari WHO/EPA/Permenkes yang resmi, classification logic dari rule-engine yang kita desain sendiri, dataset training di-generate dengan sampling terkontrol biar class balance bagus buat ML — dan begitu sensor lapangan jalan, data asli digabung pake engine yang sama."* Itu metodologi yang defensible. Ngarang "real measurement" dari paper yang sebenernya cuma 1-2 angka, terus diklaim ribuan baris data lapangan — itu yang bakal ketauan dan ngerusak nilai.

## Sumber yang dipakai (ringkas — detail lengkap di standards_reference.json)

- **WHO** — Guidelines for Drinking-water Quality, 4th ed. (2022): https://www.who.int/publications/i/item/9789240045064
- **US EPA** — National Primary/Secondary Drinking Water Regulations, 40 CFR Part 141: https://www.epa.gov/ground-water-and-drinking-water/national-primary-drinking-water-regulations
- **Permenkes RI No. 32/2017** — Standar Baku Mutu Kesehatan Lingkungan dan Persyaratan Kesehatan Air (air bersih, bukan air minum)
- **PP No. 22/2021** — Lampiran VI, baku mutu air sungai per kelas (1-4): https://jdih.setkab.go.id/PUUdoc/176367/Lampiran_VI_Salinan_PP_Nomor_22_Tahun_2021.pdf
- Beberapa jurnal akademik Indonesia (cross-reference angka, lihat field `field_study_examples` di JSON)

## Catatan penting soal `water_level_cm`

Nggak ada standar literatur water-quality yang nentuin "range aman" buat ketinggian air — itu parameter hidrologi/flood risk, bukan parameter pencemaran. Gua flag ini eksplisit di `standards_reference.json` biar nggak ada klaim sumber palsu. Di rule-engine, water_level cuma jadi flag hazard tambahan (teks `reason`), bukan masuk ke `quality_score`. Kalau project lo butuh threshold ketinggian air yang spesifik buat konteks banjir Pasuruan, itu biasanya threshold lokal (siaga 1/2/3 ala BPBD) yang harus dikalibrasi sama kondisi sungai/drainase setempat — bukan angka dari WHO.

## Field `quality_score` dan `confidence_score`

`quality_score` (0-100) itu hasil sintesis Claude yang dikalibrasi ke threshold di atas — **bukan** rumus WQI yang udah dipublikasi (NSF-WQI atau CCME-WQI beneran butuh DO, BOD, fecal coliform, nitrat yang nggak ada di sensor stack ESP32 standar). Ini didisclose biar nggak diklaim sebagai formula tervalidasi secara ilmiah — anggap aja sebagai engineered label buat training, bukan instrumen ilmiah.

`confidence_score` per baris itu juga bukan ukuran statistik formal — itu noise kecil buat ngebantu model belajar uncertainty, karena semua baris ini synthetic.

## Langkah selanjutnya kalau udah ada data ESP32 asli

Function `merge_real_data()` di `generate_dataset.py` udah disiapin. Tinggal kasih CSV hasil logging ESP32 (kolom: `ph,turbidity_ntu,water_level_cm,temperature_c,tds_ppm`), nanti dia diklasifikasi pake rule-engine yang sama biar label konsisten, terus digabung ke dataset dengan tag `real_field_measurement`.
