"""
Engine inferensi untuk SIGAP-OWML (XLM-RoBERTa + Free Energy Open-World ML).
Mendukung pemuatan model asli dari folder `./model_sigap_final` serta mode simulasi
apabila bobot model belum disalin dari Google Colab.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from data_store import DEFAULT_ENERGY_THRESHOLD, DEFAULT_ID2LABEL


@dataclass
class ModelBundle:
    mode: str  # "model" atau "simulation"
    energy_threshold: float
    id2label: Dict[int, str]
    tokenizer: object = None
    model: object = None
    device: object = None
    error_message: Optional[str] = None


def determine_priority(category: str, is_unknown: bool) -> Tuple[str, int]:
    """Menentukan label prioritas dan skor urutan (1=tertinggi, 3=terendah)."""
    if is_unknown:
        return "🔴 TINGGI (Verifikasi Bahaya Baru)", 1

    prioritas_tinggi = {
        "orang_yang_terluka_atau_meninggal",
        "pengungsi dan evakuasi",
    }
    prioritas_sedang = {
        "kerusakan_infrastruktur_dan_utilitas",
        "upaya_penyelamatan_sukarelawan_atau_donasi",
        "peringatan_dan_saran",
    }

    if category in prioritas_tinggi:
        return "🔴 TINGGI (Segera Tanggap)", 1
    if category in prioritas_sedang:
        return "🟡 SEDANG (Tindak Lanjut)", 2
    return "🟢 RENDAH (Arsip)", 3


def load_model_bundle(model_dir: str = "./model_sigap_final") -> ModelBundle:
    """Memuat XLM-RoBERTa dan owml_config.json jika tersedia; jika tidak, fallback ke simulasi."""
    config_path = os.path.join(model_dir, "owml_config.json")
    if not os.path.isdir(model_dir) or not os.path.isfile(config_path):
        return ModelBundle(
            mode="simulation",
            energy_threshold=DEFAULT_ENERGY_THRESHOLD,
            id2label=DEFAULT_ID2LABEL.copy(),
            error_message=(
                f"Folder `{model_dir}` belum ditemukan. Menjalankan Mode Simulasi UI "
                "agar aplikasi tetap dapat diuji."
            ),
        )

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        energy_threshold = float(config["energy_threshold"])
        id2label = {int(k): v for k, v in config["id2label"].items()}

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        return ModelBundle(
            mode="model",
            energy_threshold=energy_threshold,
            id2label=id2label,
            tokenizer=tokenizer,
            model=model,
            device=device,
        )
    except Exception as exc:
        return ModelBundle(
            mode="simulation",
            energy_threshold=DEFAULT_ENERGY_THRESHOLD,
            id2label=DEFAULT_ID2LABEL.copy(),
            error_message=f"Gagal memuat model dari `{model_dir}` ({exc}). Beralih ke Mode Simulasi.",
        )


def _simulate_logits_and_energy(text: str, id2label: Dict[int, str]) -> Tuple[np.ndarray, float]:
    """Menghasilkan skor simulasi berbasis kata kunci untuk pratinjau UI tanpa bobot model."""
    lower = text.lower()
    num_classes = len(id2label)
    logits = np.full(num_classes, -0.5, dtype=float)

    keyword_map = {
        0: ["peringatan", "waspada", "himbauan", "saran", "bmkg", "potensi"],
        1: ["evakuasi", "mengungsi", "pengungsi", "posko", "perahu", "terjebak", "banjir"],
        2: ["jembatan", "jalan", "putus", "rusak", "listrik", "tiang", "roboh", "bangunan"],
        3: ["luka", "korban", "meninggal", "tewas", "tertimpa", "darah", "ambulans"],
        4: ["promo", "diskon", "kopi", "jualan", "iklan"],
        5: ["info", "cuaca", "laporan", "situasi", "terkini"],
        6: ["bantuan", "donasi", "logistik", "selimut", "makanan", "relawan", "sukarelawan"],
        7: ["semoga", "tabah", "duka", "doa", "ketabahan", "simpati"],
    }

    matched_class = None
    for cls_id, words in keyword_map.items():
        if any(w in lower for w in words):
            matched_class = cls_id
            break

    # Simulasi kasus Out-of-Distribution / Unseen Class
    unseen_cues = ["lumpur panas", "gas beracun", "retakan tanah", "anak kecil", "terpisah", "aneh"]
    if any(cue in lower for cue in unseen_cues) or matched_class is None:
        logits += np.random.default_rng(abs(hash(lower)) % (2**32)).uniform(-0.2, 0.3, size=num_classes)
        energy = -3.42
    else:
        logits[matched_class] = 4.6
        energy = -5.15

    return logits, energy


def predict_texts(
    texts: List[str],
    bundle: ModelBundle,
    threshold_override: Optional[float] = None,
    temperature: float = 1.0,
) -> List[Dict]:
    """Menjalankan inferensi + deteksi Energy OWML untuk satu atau banyak teks."""
    threshold = bundle.energy_threshold if threshold_override is None else float(threshold_override)
    results: List[Dict] = []

    if bundle.mode == "model" and bundle.model is not None and bundle.tokenizer is not None:
        import torch

        inputs = bundle.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        ).to(bundle.device)

        with torch.no_grad():
            logits = bundle.model(**inputs).logits
            energies = (-temperature * torch.logsumexp(logits / temperature, dim=-1)).cpu().numpy()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred_ids = torch.argmax(logits, dim=-1).cpu().numpy()
    else:
        logits_list = []
        energies_list = []
        for t in texts:
            lg, en = _simulate_logits_and_energy(t, bundle.id2label)
            logits_list.append(lg)
            energies_list.append(en)
        logits_arr = np.vstack(logits_list)
        exp_l = np.exp(logits_arr - np.max(logits_arr, axis=-1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        pred_ids = np.argmax(logits_arr, axis=-1)
        energies = np.array(energies_list)

    for idx, text in enumerate(texts):
        energy = float(energies[idx])
        pred_id = int(pred_ids[idx])
        prob_vec = probs[idx]
        is_unknown = energy > threshold

        top_class = bundle.id2label.get(pred_id, f"class_{pred_id}")
        if is_unknown:
            kategori = "⚠️ UNKNOWN (Kategori Baru)"
            status = "Unknown"
        else:
            kategori = top_class
            status = "Dikenali"

        priority_label, priority_score = determine_priority(kategori, is_unknown)

        class_probs = {
            bundle.id2label.get(i, f"class_{i}"): float(prob_vec[i])
            for i in range(len(prob_vec))
        }

        results.append(
            {
                "text": text,
                "kategori": kategori,
                "top_known_class": top_class,
                "is_unknown": is_unknown,
                "energy": round(energy, 4),
                "threshold": round(threshold, 4),
                "margin": round(energy - threshold, 4),
                "status": status,
                "prioritas": priority_label,
                "skor_urut": priority_score,
                "probs": class_probs,
            }
        )

    return results
