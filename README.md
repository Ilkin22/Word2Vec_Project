# Ödev-2 — Word2Vec ile Metin Benzerliği Hesaplama ve Değerlendirme

**GitHub:** https://github.com/Ilkin22/Word2Vec_Project

Mohler Kısa Cevap (ASAG) veri seti üzerinde, Ödev-1'de ön işlenen **lemmatized** ve
**stemmed** veri setleriyle **16 Word2Vec modeli** eğitilir; seçilen bir giriş metnine
her model için **en benzer 5 doküman** bulunur ve sonuçlar üç yöntemle değerlendirilir:
**Cosine (objektif)**, **Anlamsal (subjektif)** ve **Jaccard (sıralama tutarlılığı)**.

## İçindekiler / Depo Yapısı

```
.
├── mohler_dataset_edited (1).csv        # Ham veri (Ödev-1 girdisi)
├── mohler_dataset_edited.csv            # Aynı ham verinin Ödev-1 notebook'u için kopyası
├── mohler_dataset_lemmatized.csv        # Ödev-1 çıktısı: lemmatize temiz veri
├── mohler_dataset_stemmed.csv           # Ödev-1 çıktısı: stem temiz veri
│
├── Word2Vec_Project12_Final_Odev_(2).ipynb   # Ödev-1 notebook'u (ön işleme + temel benzerlik)
├── Word2Vec_Odev2_Benzerlik.ipynb            # ⭐ Ödev-2 ana notebook (16 model + değerlendirme)
│
├── odev2_word2vec_benzerlik.py          # Tüm pipeline'ı çalıştıran betik (model + çıktılar)
│
├── models/                              # 16 eğitilmiş .model dosyası (~24 MB)
│   ├── word2vec_lemmatized_cbow_win2_dim100.model
│   ├── word2vec_lemmatized_skipgram_win2_dim100.model
│   ├── ... (toplam 16)
│   └── word2vec_stemmed_skipgram_win4_dim300.model
│
├── outputs/                             # Tablolar, JSON, heatmap
│   ├── documents.csv                              # document_id / content kataloğu
│   ├── gorev1_en_yakin_kelimeler.csv              # her model için en yakın 5 kelime
│   ├── gorev2_top5_detayli.csv                    # 16×5 = 80 benzer metin (tam çıktı)
│   ├── degerlendirme1_cosine.csv                  # cosine objektif tablo
│   ├── degerlendirme2_anlamsal.csv                # anlamsal (subjektif) puanlar
│   ├── degerlendirme3_jaccard_matris.csv          # 16×16 Jaccard matrisi
│   ├── degerlendirme3_jaccard_heatmap.png         # Jaccard ısı haritası
│   └── ozet_sonuclar.json                         # tüm sonuçların özeti
│
└── report/
    └── Word2Vec_Odev2_Rapor.pdf         # ⭐ Rapor (DBS'ye teslim edilen PDF)
```

## Model İsimlendirmesi

`word2vec_<veriseti>_<tip>_win<pencere>_dim<boyut>.model`

| Parametre   | Değerler            |
|-------------|---------------------|
| veriseti    | lemmatized, stemmed |
| tip         | cbow, skipgram      |
| window      | 2, 4                |
| vector_size | 100, 300            |

Toplam: 2 veri seti × 2 tip × 2 pencere × 2 boyut = **16 model**.

## Kurulum

Python 3.10+ önerilir.

```bash
pip install gensim nltk scikit-learn pandas numpy matplotlib seaborn jupyter ipykernel
```

## Çalıştırma

### 1) Tek komutla tüm pipeline (model eğitimi + çıktılar)

```bash
python odev2_word2vec_benzerlik.py
```

Bu komut 16 modeli `models/` klasörüne eğitip kaydeder ve tüm değerlendirme
tablolarını + Jaccard heatmap'ini `outputs/` klasörüne yazar.

### 2) Notebook (sunum / inceleme)

```bash
jupyter notebook Word2Vec_Odev2_Benzerlik.ipynb
```

Notebook tüm adımları (eğitim, benzerlik, üç değerlendirme, heatmap) sırayla
çalıştırır ve çıktıları satır içinde gösterir.

> Yeniden üretilebilirlik için modeller `workers=1`, `seed=42`, `min_count=2`,
> `epochs=20` ile eğitilmiştir.

## Giriş (Sorgu) Metni

Veri seti içinden seçilmiştir (soru 8.1 — *"What is a stack?"*):

> *"A data structure for storing items which are to be accessed in last-in
> first-out order that can be implemented in three ways."*

Her model bu metne en benzer 5 dokümanı getirir; sonuçlar raporda karşılaştırılır.

## Önemli Notlar

- **Anlamsal (subjektif) puanlar** 1–5 ölçeğinde, her benzer metnin giriş metniyle
  konu yakınlığına göre elle değerlendirilmiştir
  (`outputs/degerlendirme2_anlamsal.csv`).
- 16 modelin toplam boyutu ~24 MB olduğundan modeller doğrudan bu depodadır;
  ayrı bir Google Drive bağlantısına gerek yoktur. (Gerekirse Drive linki rapora
  eklenmelidir ve herkese açık olmalıdır.)
