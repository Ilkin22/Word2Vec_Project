# -*- coding: utf-8 -*-
"""
Ödev-2: Eğitilen Word2Vec Modelleriyle Metin Benzerliği Hesaplama ve Değerlendirme
====================================================================================

Bu betik, Ödev-1'de ön işlenen iki temiz veri seti (lemmatized ve stemmed)
üzerinde 8'er parametre setiyle toplam 16 Word2Vec modeli eğitir, seçilen bir
giriş metnine en benzer 5 dokümanı her model için bulur ve üç ayrı değerlendirme
(cosine / objektif, anlamsal / subjektif, Jaccard sıralama tutarlılığı) üretir.

Tüm çıktılar:
  - models/      : 16 adet .model dosyası
  - outputs/     : CSV tablolar, JSON sonuçlar, Jaccard heatmap (PNG)

Yeniden üretilebilirlik için workers=1 ve sabit seed kullanılmıştır.
"""

import os
import io
import sys
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from gensim.models import Word2Vec
from sklearn.metrics.pairwise import cosine_similarity

# Windows konsolunda Türkçe karakter sorununu önlemek için
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# --------------------------------------------------------------------------- #
# 0. Sabitler ve yollar
# --------------------------------------------------------------------------- #
SEED = 42
MIN_COUNT = 2
EPOCHS = 20

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

LEM_CSV = os.path.join(BASE_DIR, "mohler_dataset_lemmatized.csv")
STEM_CSV = os.path.join(BASE_DIR, "mohler_dataset_stemmed.csv")

# Giriş (sorgu) metni olarak kullanılacak satırın indeksi (veri setinden seçildi).
# 8.1 "What is a stack?" sorusuna verilmiş, açık ve anlamlı bir tanım cevabı:
#   "A data structure for storing items which are to be accessed in last-in
#    first-out order that can be implemented in three ways."
# Bu metin hem net bir kavram (stack/LIFO) içerir hem de ilişkili veri yapılarıyla
# (queue, linked list, tree) kısmi örtüştüğü için modelleri anlamlı biçimde ayrıştırır.
QUERY_ROW_INDEX = 1256

# Görev-1 örneği için tüm modellerde ortak gösterilecek "önemli kelime" adayları.
PROBE_WORD_CANDIDATES = ["list", "data", "pointer", "program", "function"]

TOP_K = 5

# 8 parametre seti (PDF'te verilen sırayla)
PARAMETER_SETS = [
    {"model_type": "cbow",     "window": 2, "vector_size": 100},
    {"model_type": "skipgram", "window": 2, "vector_size": 100},
    {"model_type": "cbow",     "window": 4, "vector_size": 100},
    {"model_type": "skipgram", "window": 4, "vector_size": 100},
    {"model_type": "cbow",     "window": 2, "vector_size": 300},
    {"model_type": "skipgram", "window": 2, "vector_size": 300},
    {"model_type": "cbow",     "window": 4, "vector_size": 300},
    {"model_type": "skipgram", "window": 4, "vector_size": 300},
]


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# 1. Veri yükleme
# --------------------------------------------------------------------------- #
def tokenize(text):
    """Önceden işlenmiş metni boşluklardan token listesine çevirir."""
    if isinstance(text, str) and text.strip():
        return text.split()
    return []


log("1) Ön işlenmiş veri setleri yükleniyor...")
lem_df = pd.read_csv(LEM_CSV)
stem_df = pd.read_csv(STEM_CSV)

# İki dosya da aynı kaynak satırlardan üretildiği için satır hizası aynıdır.
assert len(lem_df) == len(stem_df), "Lemmatized ve stemmed satır sayıları eşleşmiyor!"
assert (lem_df["student_answer"].fillna("") == stem_df["student_answer"].fillna("")).all(), \
    "Satır hizası bozuk: student_answer kolonları eşleşmiyor."

log(f"   Lemmatized: {lem_df.shape}, Stemmed: {stem_df.shape}")


# --------------------------------------------------------------------------- #
# 2. Eğitim korpuslarının hazırlanması
#    Her veri seti için soru + anahtar cevap + öğrenci cevabı metinleri ayrı
#    birer "cümle/doküman" olarak kullanılır (daha geniş kelime dağarcığı).
# --------------------------------------------------------------------------- #
def build_corpus(df, suffix):
    cols = [f"question_{suffix}", f"desired_answer_{suffix}", f"student_answer_{suffix}"]
    sentences = []
    for col in cols:
        sentences.extend(tokenize(x) for x in df[col].tolist())
    return [s for s in sentences if len(s) > 0]


lem_corpus = build_corpus(lem_df, "lemmatized")
stem_corpus = build_corpus(stem_df, "stemmed")
log(f"2) Eğitim korpusu - Lemmatized: {len(lem_corpus)} cümle, Stemmed: {len(stem_corpus)} cümle")


# --------------------------------------------------------------------------- #
# 3. Görev-1: 16 Word2Vec modelinin eğitilmesi ve kaydedilmesi
# --------------------------------------------------------------------------- #
def model_name(dataset, params):
    return (f"word2vec_{dataset}_{params['model_type']}_"
            f"win{params['window']}_dim{params['vector_size']}")


def train_all_models(corpus, dataset):
    models = {}
    for params in PARAMETER_SETS:
        sg = 1 if params["model_type"] == "skipgram" else 0
        name = model_name(dataset, params)
        model = Word2Vec(
            sentences=corpus,
            vector_size=params["vector_size"],
            window=params["window"],
            sg=sg,
            min_count=MIN_COUNT,
            workers=1,          # yeniden üretilebilirlik için tek işçi
            seed=SEED,
            epochs=EPOCHS,
        )
        path = os.path.join(MODELS_DIR, name + ".model")
        model.save(path)
        models[name] = model
        log(f"   [+] {name}  | vocab={len(model.wv.index_to_key)}  -> kaydedildi")
    return models


log("3) Görev-1: 16 Word2Vec modeli eğitiliyor...")
log("   --- Lemmatized veri seti (8 model) ---")
lem_models = train_all_models(lem_corpus, "lemmatized")
log("   --- Stemmed veri seti (8 model) ---")
stem_models = train_all_models(stem_corpus, "stemmed")

# Tüm modeller tek sözlükte (sıralı): önce lemmatized 8, sonra stemmed 8
all_models = {}
all_models.update(lem_models)
all_models.update(stem_models)
MODEL_NAMES = list(all_models.keys())
# Hangi modelin hangi veri setine ait olduğunu bilmek için harita
model_dataset = {n: ("lemmatized" if "lemmatized" in n else "stemmed") for n in MODEL_NAMES}


# --------------------------------------------------------------------------- #
# 3b. Görev-1: Her model için seçilen önemli kelimenin en yakın 5 kelimesi
# --------------------------------------------------------------------------- #
def pick_probe_word(models):
    """Tüm modellerin sözlüğünde bulunan ilk aday kelimeyi seçer."""
    for w in PROBE_WORD_CANDIDATES:
        if all(w in m.wv for m in models.values()):
            return w
    # Hiçbiri yoksa en sık modelde bulunanı dene
    return PROBE_WORD_CANDIDATES[0]


probe_word = pick_probe_word(all_models)
log(f"3b) Görev-1 örnek kelime (tüm modellerde mevcut): '{probe_word}'")

nearest_rows = []
for name in MODEL_NAMES:
    model = all_models[name]
    if probe_word in model.wv:
        sims = model.wv.most_similar(probe_word, topn=TOP_K)
        pretty = ", ".join(f"{w} ({s:.3f})" for w, s in sims)
    else:
        sims = []
        pretty = "(kelime sözlükte yok)"
    nearest_rows.append({
        "model": name,
        "probe_word": probe_word,
        "nearest_top5": pretty,
        "raw": json.dumps(sims, ensure_ascii=False),
    })

nearest_df = pd.DataFrame(nearest_rows)
nearest_df.to_csv(os.path.join(OUT_DIR, "gorev1_en_yakin_kelimeler.csv"),
                  index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------- #
# 4. Doküman korpusu + giriş (sorgu) metni
#    Her öğrenci cevabı bir "doküman" (content) olarak ele alınır.
#    Hem lemmatized hem stemmed içeriği boş olmayan satırlar tutulur.
# --------------------------------------------------------------------------- #
log("4) Doküman korpusu ve giriş metni hazırlanıyor...")

docs = pd.DataFrame({
    "row_index": lem_df.index,
    "question_id": lem_df["id"].astype(str),
    "question": lem_df["question"].astype(str),
    "original_answer": lem_df["student_answer"].astype(str),
    "content_lemmatized": lem_df["student_answer_lemmatized"].fillna("").astype(str),
    "content_stemmed": stem_df["student_answer_stemmed"].fillna("").astype(str),
})
docs["document_id"] = docs["row_index"].apply(lambda i: f"doc_{i:04d}")

# Boş içerikli dokümanları (ör. "#NAME?" -> boş) çıkar
nonempty = (docs["content_lemmatized"].str.strip() != "") & \
           (docs["content_stemmed"].str.strip() != "")
docs = docs[nonempty].reset_index(drop=True)
log(f"   Toplam doküman (boş olmayan): {len(docs)}")

# Giriş metni (sorgu) — seçilen satır
query_row = docs[docs["row_index"] == QUERY_ROW_INDEX]
assert len(query_row) == 1, f"Sorgu satırı {QUERY_ROW_INDEX} doküman korpusunda bulunamadı!"
query_row = query_row.iloc[0]
QUERY_DOC_ID = query_row["document_id"]

query_info = {
    "document_id": QUERY_DOC_ID,
    "question_id": query_row["question_id"],
    "question": query_row["question"],
    "original_answer": query_row["original_answer"],
    "content_lemmatized": query_row["content_lemmatized"],
    "content_stemmed": query_row["content_stemmed"],
}
log(f"   Giriş metni (doc_id={QUERY_DOC_ID}, soru={query_info['question_id']}):")
log(f"     RAW: {query_info['original_answer']}")

# Doküman kataloğunu kaydet (PDF'teki document_id / content yapısı)
docs[["document_id", "question_id", "question",
      "original_answer", "content_lemmatized", "content_stemmed"]].to_csv(
    os.path.join(OUT_DIR, "documents.csv"), index=False, encoding="utf-8-sig")

# Hızlı erişim için doc_id -> bilgi haritası
doc_lookup = docs.set_index("document_id").to_dict("index")


# --------------------------------------------------------------------------- #
# 5. Görev-2: Cosine benzerliğine göre her model için en benzer 5 doküman
# --------------------------------------------------------------------------- #
def average_vector(tokens, model):
    """Metindeki kelimelerin model vektörlerinin aritmetik ortalaması.
    Sözlükte olmayan kelimeler atlanır; hiç kelime yoksa SIFIR VEKTÖR döner."""
    vectors = [model.wv[w] for w in tokens if w in model.wv]
    if len(vectors) == 0:
        return np.zeros(model.wv.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def top5_similar(model, content_col, query_tokens):
    """Sorgu metnine en benzer 5 dokümanı (sorgu hariç) döndürür."""
    qvec = average_vector(query_tokens, model).reshape(1, -1)
    if not np.any(qvec):
        # Sorgu tamamen sözlük dışıysa hiçbir anlamlı benzerlik yok
        return []

    doc_ids = docs["document_id"].tolist()
    mat = np.vstack([average_vector(tokenize(c), model) for c in docs[content_col].tolist()])

    sims = cosine_similarity(qvec, mat)[0]
    # Sıfır vektörlü dokümanların benzerliğini 0 yap (NaN koruması)
    zero_mask = ~np.any(mat, axis=1)
    sims[zero_mask] = 0.0

    order = np.argsort(-sims)
    results = []
    for idx in order:
        did = doc_ids[idx]
        if did == QUERY_DOC_ID:
            continue  # sorgunun kendisini hariç tut
        results.append((did, float(sims[idx])))
        if len(results) == TOP_K:
            break
    return results


log("5) Görev-2: Her model için en benzer 5 doküman hesaplanıyor (16 x 5 = 80)...")
query_tokens_lem = tokenize(query_info["content_lemmatized"])
query_tokens_stem = tokenize(query_info["content_stemmed"])

per_model_top5 = {}   # model_name -> [(doc_id, score), ...]
for name in MODEL_NAMES:
    model = all_models[name]
    if model_dataset[name] == "lemmatized":
        results = top5_similar(model, "content_lemmatized", query_tokens_lem)
    else:
        results = top5_similar(model, "content_stemmed", query_tokens_stem)
    per_model_top5[name] = results
    log(f"   [{name}] -> " + ", ".join(f"{d}:{s:.3f}" for d, s in results))


# --------------------------------------------------------------------------- #
# 5b. Top-5 sonuçlarının ayrıntılı (tam metinli) kaydı
# --------------------------------------------------------------------------- #
detail_rows = []
for name in MODEL_NAMES:
    for rank, (did, score) in enumerate(per_model_top5[name], start=1):
        info = doc_lookup[did]
        detail_rows.append({
            "model": name,
            "rank": rank,
            "document_id": did,
            "cosine_score": round(score, 4),
            "question_id": info["question_id"],
            "question": info["question"],
            "similar_text": info["original_answer"],
        })
detail_df = pd.DataFrame(detail_rows)
detail_df.to_csv(os.path.join(OUT_DIR, "gorev2_top5_detayli.csv"),
                 index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------- #
# 6. Değerlendirme-1: Cosine (Objektif) tablo
# --------------------------------------------------------------------------- #
log("6) Değerlendirme-1: Cosine (objektif) tablo...")
cosine_rows = []
for name in MODEL_NAMES:
    res = per_model_top5[name]
    ids = [d for d, _ in res]
    scores = [s for _, s in res]
    avg = float(np.mean(scores)) if scores else 0.0
    cosine_rows.append({
        "model": name,
        "top5_document_ids": ", ".join(ids),
        "cosine_scores": ", ".join(f"{s:.3f}" for s in scores),
        "ortalama_cosine": round(avg, 4),
    })
cosine_eval_df = pd.DataFrame(cosine_rows).sort_values(
    "ortalama_cosine", ascending=False).reset_index(drop=True)
cosine_eval_df.to_csv(os.path.join(OUT_DIR, "degerlendirme1_cosine.csv"),
                      index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------- #
# 7. Değerlendirme-2: Anlamsal (Subjektif) puanlama
#    Her benzer metne, giriş metniyle (stack / LIFO veri yapısı) konu yakınlığına
#    göre 1-5 arası bir anlamsal benzerlik puanı verilir.
# --------------------------------------------------------------------------- #
log("7) Değerlendirme-2: Anlamsal (subjektif) puanlama...")

QUERY_QID = query_info["question_id"]  # "8.1" (What is a stack?)
# Konu grupları (soru kimliğinin ön eki bölüm/konuyu verir). Puanlama ölçütü:
# 5 = aynı soru (stack), 4 = stack ailesi / kuyruk, 3 = diğer temel veri yapısı,
# 1 = tamamen farklı konu.
STACK_FAMILY = {"8.1", "8.2", "8.3", "8.4", "8.6", "8.7", "12.7"}   # stack tanım/operasyon/implementasyon
QUEUE_FAMILY = {"9.1", "9.2", "9.3", "9.4", "9.6", "12.6"}          # kuyruk: en analojik yapı (LIFO/FIFO)
OTHER_DS_QIDS = {"7.1", "7.2", "7.3", "7.4", "7.5", "7.6", "7.7", "12.5",   # linked list
                 "4.1", "4.2", "4.3", "4.4", "4.5",                         # array
                 "10.1", "10.2", "10.3", "10.4", "10.5", "10.6", "10.7",
                 "12.8", "12.9", "12.11",                                   # tree
                 "6.1", "6.2", "6.3", "6.4", "6.5", "6.6", "6.7", "12.1"}   # pointer


def semantic_score(qid):
    """Sorgu (stack) ile getirilen dokümanın konu yakınlığına göre 1-5 puan."""
    qid = str(qid)
    if qid == QUERY_QID:
        return 5  # aynı soru: "stack nedir" -> neredeyse aynı tema, çok güçlü benzerlik
    if qid in STACK_FAMILY:
        return 4  # stack ailesinden başka bir soru (operasyon/implementasyon) -> açık benzerlik
    if qid in QUEUE_FAMILY:
        return 4  # kuyruk: stack'e en analojik veri yapısı -> anlamlı benzerlik
    if qid in OTHER_DS_QIDS:
        return 3  # diğer temel veri yapısı (liste/dizi/ağaç/pointer) -> ortalama benzerlik
    return 1      # tamamen farklı konu (ör. prototip, sınıf, sıralama, özyineleme)


subjective_rows = []
subjective_detail_rows = []
for name in MODEL_NAMES:
    res = per_model_top5[name]
    scores = []
    for rank, (did, _) in enumerate(res, start=1):
        info = doc_lookup[did]
        sc = semantic_score(info["question_id"])
        scores.append(sc)
        subjective_detail_rows.append({
            "model": name,
            "rank": rank,
            "document_id": did,
            "question_id": info["question_id"],
            "anlamsal_puan_1_5": sc,
            "similar_text": info["original_answer"],
        })
    avg = float(np.mean(scores)) if scores else 0.0
    subjective_rows.append({
        "model": name,
        "anlamsal_puanlar": ", ".join(str(s) for s in scores),
        "ortalama_anlamsal": round(avg, 3),
    })

subjective_eval_df = pd.DataFrame(subjective_rows).sort_values(
    "ortalama_anlamsal", ascending=False).reset_index(drop=True)
subjective_eval_df.to_csv(os.path.join(OUT_DIR, "degerlendirme2_anlamsal.csv"),
                          index=False, encoding="utf-8-sig")
pd.DataFrame(subjective_detail_rows).to_csv(
    os.path.join(OUT_DIR, "degerlendirme2_anlamsal_detayli.csv"),
    index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------- #
# 8. Değerlendirme-3: Jaccard sıralama tutarlılığı (16x16) + heatmap
# --------------------------------------------------------------------------- #
log("8) Değerlendirme-3: Jaccard 16x16 matris ve heatmap...")
top5_sets = {name: set(d for d, _ in per_model_top5[name]) for name in MODEL_NAMES}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


n = len(MODEL_NAMES)
jac = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        jac[i, j] = jaccard(top5_sets[MODEL_NAMES[i]], top5_sets[MODEL_NAMES[j]])

# Kısa etiketler (heatmap okunabilirliği için)
def short_label(name):
    return (name.replace("word2vec_", "")
                .replace("lemmatized", "lem")
                .replace("stemmed", "stem")
                .replace("skipgram", "sg")
                .replace("cbow", "cbow"))


short_labels = [short_label(x) for x in MODEL_NAMES]
jaccard_df = pd.DataFrame(jac, index=MODEL_NAMES, columns=MODEL_NAMES)
jaccard_df.to_csv(os.path.join(OUT_DIR, "degerlendirme3_jaccard_matris.csv"),
                  encoding="utf-8-sig")

plt.figure(figsize=(13, 11))
sns.heatmap(jac, xticklabels=short_labels, yticklabels=short_labels,
            annot=True, fmt=".2f", cmap="viridis", square=True,
            cbar_kws={"label": "Jaccard benzerliği"}, annot_kws={"size": 7})
plt.title(f"Jaccard Sıralama Tutarlılığı (ilk {TOP_K} doküman) — 16 Word2Vec Modeli",
          fontsize=12)
plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
heatmap_path = os.path.join(OUT_DIR, "degerlendirme3_jaccard_heatmap.png")
plt.savefig(heatmap_path, dpi=150)
plt.close()
log(f"   Heatmap kaydedildi: {heatmap_path}")

# En çok benzeyen model çiftleri (köşegen hariç)
pairs = []
for i in range(n):
    for j in range(i + 1, n):
        pairs.append((MODEL_NAMES[i], MODEL_NAMES[j], jac[i, j]))
pairs.sort(key=lambda x: -x[2])
top_pairs = pairs[:10]


# --------------------------------------------------------------------------- #
# 9. Özet JSON (tüm sonuçlar tek dosyada)
# --------------------------------------------------------------------------- #
summary = {
    "config": {
        "seed": SEED, "min_count": MIN_COUNT, "epochs": EPOCHS,
        "top_k": TOP_K, "n_documents": int(len(docs)),
        "n_train_sentences_lem": len(lem_corpus),
        "n_train_sentences_stem": len(stem_corpus),
        "vocab_sizes": {name: len(all_models[name].wv.index_to_key) for name in MODEL_NAMES},
    },
    "query": query_info,
    "probe_word": probe_word,
    "model_names": MODEL_NAMES,
    "nearest_words": nearest_rows,
    "per_model_top5": {
        name: [{"document_id": d, "cosine": s,
                "question_id": doc_lookup[d]["question_id"],
                "text": doc_lookup[d]["original_answer"]}
               for d, s in per_model_top5[name]]
        for name in MODEL_NAMES
    },
    "cosine_eval": cosine_eval_df.to_dict("records"),
    "subjective_eval": subjective_eval_df.to_dict("records"),
    "jaccard_top_pairs": [{"model_a": a, "model_b": b, "jaccard": round(v, 3)}
                          for a, b, v in top_pairs],
}
with open(os.path.join(OUT_DIR, "ozet_sonuclar.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

log("\n=== TAMAMLANDI ===")
log(f"Modeller: {MODELS_DIR}")
log(f"Çıktılar: {OUT_DIR}")
log(f"En iyi cosine ortalaması: {cosine_eval_df.iloc[0]['model']} "
    f"({cosine_eval_df.iloc[0]['ortalama_cosine']})")
log(f"En yüksek anlamsal ortalaması: {subjective_eval_df.iloc[0]['model']} "
    f"({subjective_eval_df.iloc[0]['ortalama_anlamsal']})")
