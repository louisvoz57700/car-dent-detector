"""
DentContext AI - Schémas de données Pydantic v2
Définition des structures pour la détection de bosses et leur mesure par tag ArUco.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Coordonnées d'une boîte englobante."""
    x1: float = Field(..., description="Coordonnée X supérieure gauche")
    y1: float = Field(..., description="Coordonnée Y supérieure gauche")
    x2: float = Field(..., description="Coordonnée X inférieure droite")
    y2: float = Field(..., description="Coordonnée Y inférieure droite")
    width: float = Field(..., description="Largeur de la boîte")
    height: float = Field(..., description="Hauteur de la boîte")


class ArucoTagInfo(BaseModel):
    """Informations sur un tag ArUco détecté pour la calibration d'échelle métrique réelle."""
    tag_id: int = Field(..., description="Identifiant du tag ArUco (0, 1 ou 2)")
    center_x: float = Field(..., description="Centre X du tag en pixels")
    center_y: float = Field(..., description="Centre Y du tag en pixels")
    side_pixels: float = Field(..., description="Taille moyenne du côté du tag en pixels")
    physical_size_mm: float = Field(default=30.0, description="Taille physique réelle du tag (30 mm = 3 cm)")
    mm_per_pixel: float = Field(..., description="Échelle : millimètres par pixel")
    corners: List[List[float]] = Field(default_factory=list, description="4 coins du tag [[x, y], ...]")


class DentDetection(BaseModel):
    """Impact détecté (classe unique : bosse)."""
    id: int = Field(..., description="Identifiant unique de la bosse dans l'image")
    class_id: int = Field(default=0, description="Index de classe (0: bosse)")
    class_name: str = Field(default="bosse", description="Nom de la classe ('bosse')")
    label: str = Field(default="Bosse", description="Libellé lisible de la bosse")
    estimated_size_mm: Optional[str] = Field(default="Localisation impact", description="Description de l'impact")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Score de confiance du modèle")
    box: BoundingBox = Field(..., description="Coordonnées absolues en pixels")
    box_normalized: BoundingBox = Field(..., description="Coordonnées normalisées [0..1]")
    polygon: Optional[List[List[float]]] = Field(default=None, description="Coordonnées en pixels [[x, y], ...] du polygone de masque")
    polygon_normalized: Optional[List[List[float]]] = Field(default=None, description="Coordonnées normalisées [[x, y], ...] du polygone")
    color_hex: str = Field(default="#EF4444", description="Code couleur pour l'affichage")
    engine: str = Field(default="yolo26s", description="Moteur de détection : yolo26s ou optical")
    model_source: Optional[str] = Field(default="A", description="Modèle source ('A', 'B' ou 'both')")
    match_status: Optional[str] = Field(default=None, description="Statut de correspondance ('both', 'only_a', 'only_b')")
    part_name: Optional[str] = Field(default=None, description="Nom technique de l'élément carrosserie")
    part_name_fr: Optional[str] = Field(default=None, description="Libellé en français de l'élément (ex: Portière avant gauche)")
    part_icon: Optional[str] = Field(default=None, description="Emoji de l'élément (ex: 🚪)")
    real_size_mm: Optional[float] = Field(default=None, description="Diamètre réel calculé en millimètres via ArUco")
    real_size_cm: Optional[float] = Field(default=None, description="Diamètre réel calculé en centimètres")
    real_width_mm: Optional[float] = Field(default=None, description="Largeur réelle en mm")
    real_height_mm: Optional[float] = Field(default=None, description="Hauteur réelle en mm")
    scale_calibrated: bool = Field(default=False, description="Vrai si la taille est calibrée par tag ArUco (30mm)")
    measure_reliable: Optional[bool] = Field(default=None, description="Vrai si la bosse est assez proche du tag pour une mesure fiable (homographie)")
    calibration_tag_id: Optional[int] = Field(default=None, description="ID du tag ArUco ayant servi à la calibration (0, 1 ou 2)")


class ModelItem(BaseModel):
    """Informations sur un modèle disponible dans /models."""
    filename: str = Field(..., description="Nom de fichier du modèle")
    name: str = Field(..., description="Nom d'affichage lisible")
    size_mb: float = Field(..., description="Taille du fichier en Mo")
    is_default: bool = Field(default=False, description="Vrai si modèle actif par défaut")


class ModelComparisonData(BaseModel):
    """Métriques et résultats comparatifs entre 2 modèles IA sur la même image."""
    model_a: str = Field(..., description="Nom du premier modèle (A)")
    model_b: str = Field(..., description="Nom du second modèle (B)")
    total_a: int = Field(..., description="Nombre de bosses détectées par Modèle A")
    total_b: int = Field(..., description="Nombre de bosses détectées par Modèle B")
    common_count: int = Field(default=0, description="Bosses identifiées simultanément par les 2 modèles (accord)")
    exclusive_a_count: int = Field(default=0, description="Bosses détectées uniquement par Modèle A")
    exclusive_b_count: int = Field(default=0, description="Bosses détectées uniquement par Modèle B")
    detections_b: List[DentDetection] = Field(default_factory=list, description="Détections du modèle B")
    dual_comparison_image_url: Optional[str] = Field(None, description="URL de l'image comparative Modèle A vs B")
    inference_time_a_ms: Optional[float] = Field(None, description="Temps d'inférence Modèle A en ms")
    inference_time_b_ms: Optional[float] = Field(None, description="Temps d'inférence Modèle B en ms")
    timing_a: Optional["InferenceTimingDetail"] = Field(None, description="Décomposition temporelle Modèle A")
    timing_b: Optional["InferenceTimingDetail"] = Field(None, description="Décomposition temporelle Modèle B")


class InferenceTimingDetail(BaseModel):
    """Décomposition précise des étapes temporelles de l'inférence YOLO (ms et FPS)."""
    preprocess_ms: float = Field(default=0.0, description="Temps de pré-traitement (resize, normalisation tenseurs) en ms")
    inference_ms: float = Field(default=0.0, description="Temps de passage avant dans le réseau neuronal YOLO (GPU/MPS) en ms")
    postprocess_ms: float = Field(default=0.0, description="Temps de post-traitement (NMS anti-doublons, seuillage) en ms")
    total_ms: float = Field(default=0.0, description="Temps total cumulé en ms")
    fps: float = Field(default=0.0, description="Cadence de traitement équivalente en images/seconde (FPS)")


class CarPartItem(BaseModel):
    """Élément de carrosserie automobile segmenté par IA."""
    id: int = Field(..., description="Identifiant unique de la pièce")
    class_id: int = Field(..., description="Index de classe du modèle de segmentation")
    class_name: str = Field(..., description="Nom technique de la classe (ex: hood, left_front-door)")
    name_fr: str = Field(..., description="Libellé français officiel (ex: Portière avant gauche)")
    icon: str = Field(default="🚗", description="Emoji de la pièce")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confiance de segmentation")
    box: BoundingBox = Field(..., description="Boîte englobante en pixels")
    box_normalized: BoundingBox = Field(..., description="Boîte englobante normalisée")
    polygon: List[List[float]] = Field(default_factory=list, description="Contour polygone en pixels [[x, y], ...]")
    polygon_normalized: List[List[float]] = Field(default_factory=list, description="Contour polygone normalisé [[x, y], ...]")
    color_hex: str = Field(default="#38bdf8", description="Couleur d'affichage")
    dents_count: int = Field(default=0, description="Nombre de bosses situées sur cette pièce")


class CarPartSummaryItem(BaseModel):
    """Synthèse des impacts par élément de carrosserie."""
    part_name: str = Field(..., description="Nom technique")
    name_fr: str = Field(..., description="Libellé français")
    icon: str = Field(default="🚗", description="Emoji de la pièce")
    count: int = Field(default=0, description="Nombre de bosses sur cette pièce")


class AnalysisResponse(BaseModel):
    """Réponse complète renvoyée au frontend mobile après analyse."""
    analysis_id: str = Field(..., description="Identifiant unique de l'analyse")
    status: str = Field(default="success", description="Statut de l'analyse")
    timestamp: str = Field(..., description="Date et heure de l'analyse (ISO 8601)")
    image_width: int = Field(..., description="Largeur de l'image analysée en pixels")
    image_height: int = Field(..., description="Hauteur de l'image analysée en pixels")
    total_dents: int = Field(..., description="Nombre total de bosses détectées")
    detections: List[DentDetection] = Field(default_factory=list, description="Liste des bosses détectées")
    car_parts: List[CarPartItem] = Field(default_factory=list, description="Éléments de carrosserie segmentés")
    parts_summary: List[CarPartSummaryItem] = Field(default_factory=list, description="Répartition des bosses par pièce")
    detection_engine: str = Field(default="YOLO26s Fine-Tuné", description="Moteur de détection utilisé")
    annotated_image_url: Optional[str] = Field(None, description="URL relative de l'image annotée")
    annotated_image_base64: Optional[str] = Field(None, description="Image annotée en base64 pour affichage direct")
    annotated_parts_image_url: Optional[str] = Field(None, description="URL de l'image avec masques de pièces")
    raw_image_url: Optional[str] = Field(None, description="URL relative de l'image originale sans annotations")
    raw_image_base64: Optional[str] = Field(None, description="Image originale en base64 pour affichage direct et sélectif")
    comparison_image_url: Optional[str] = Field(None, description="URL relative de l'image comparative avant/après")
    comparison: Optional[ModelComparisonData] = Field(None, description="Résultat du mode comparatif 2 modèles")
    inference_time_ms: Optional[float] = Field(None, description="Temps de calcul d'inférence en millisecondes")
    timing: Optional[InferenceTimingDetail] = Field(None, description="Décomposition précise du temps d'inférence (pré, IA, post, FPS)")
    aruco_calibrated: bool = Field(default=False, description="Vrai si au moins un tag ArUco (ID 0, 1, 2) a calibré l'échelle")
    aruco_tags: List[ArucoTagInfo] = Field(default_factory=list, description="Liste des tags ArUco détectés")
    scale_mm_per_pixel: Optional[float] = Field(None, description="Facteur d'échelle mm par pixel moyen")


class BatchAnalysisResponse(BaseModel):
    """Réponse complète pour un lot (batch) de photos de carrosserie analysées."""
    batch_id: str = Field(..., description="Identifiant unique du lot de photos")
    status: str = Field(default="success")
    timestamp: str = Field(...)
    total_images: int = Field(..., description="Nombre d'images analysées")
    total_dents: int = Field(..., description="Nombre total de bosses cumulées sur l'ensemble des photos")
    detection_engine: str = Field(default="YOLO26s Fine-Tuné")
    total_inference_time_ms: Optional[float] = Field(None, description="Temps total de calcul d'inférence en millisecondes")
    average_inference_time_ms: Optional[float] = Field(None, description="Temps moyen d'inférence par photo en millisecondes")
    timing_summary: Optional[InferenceTimingDetail] = Field(None, description="Décomposition moyenne des temps du lot")
    aruco_calibrated: bool = Field(default=False, description="Vrai si au moins une photo du lot est calibrée par ArUco")
    analyses: List[AnalysisResponse] = Field(default_factory=list, description="Résultat détaillé pour chaque photo")


class HealthResponse(BaseModel):
    """Vérification de santé de l'API backend."""
    status: str = Field(default="healthy")
    model_name: str = Field(default="YOLO26s DentContext AI (Classe Unique : Bosse)")
    model_loaded: bool = Field(default=True)
    imgsz: int = Field(default=1024)
    conf: float = Field(default=0.20)
    device: str = Field(default="cpu")

