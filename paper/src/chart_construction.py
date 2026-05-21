"""Chart extraction and quality gating for repaired meshes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.chart_validation import VALID_DISK, analyze_chart, face_components, local_faces_from_global


@dataclass(frozen=True)
class ChartQualityGate:
    """Thresholds used to decide whether a chart is solver-ready."""

    min_faces: int = 16
    max_aspect_ratio: float = 1000.0
    min_area: float = 1.0e-8


@dataclass(frozen=True)
class Chart:
    """A solver-ready chart extracted from a repaired mesh."""

    chart_id: int
    vertices: np.ndarray
    faces: np.ndarray
    source_vertex_ids: np.ndarray
    source_face_ids: np.ndarray
    analysis: dict

    def to_report(self) -> dict:
        return {
            "chart_id": self.chart_id,
            "vertices": int(self.vertices.shape[0]),
            "faces": int(self.faces.shape[0]),
            "source_vertices": int(self.source_vertex_ids.size),
            "source_faces": int(self.source_face_ids.size),
            "analysis": self.analysis,
        }


@dataclass(frozen=True)
class RejectedChart:
    """A chart component that was rejected before neural optimization."""

    component_id: int
    vertices: np.ndarray
    faces: np.ndarray
    source_vertex_ids: np.ndarray
    source_face_ids: np.ndarray
    source_faces: int
    source_vertices: int
    reasons: list[str]
    analysis: dict

    def to_report(self) -> dict:
        return {
            "component_id": int(self.component_id),
            "source_faces": int(self.source_faces),
            "source_vertices": int(self.source_vertices),
            "reasons": list(self.reasons),
            "analysis": self.analysis,
        }


@dataclass(frozen=True)
class ChartConstructionResult:
    """Output of component splitting and quality gating."""

    kept: list[Chart]
    rejected: list[RejectedChart]
    gate: ChartQualityGate

    def to_report(self) -> dict:
        return {
            "gate": asdict(self.gate),
            "kept_count": len(self.kept),
            "rejected_count": len(self.rejected),
            "kept_faces": int(sum(chart.faces.shape[0] for chart in self.kept)),
            "rejected_faces": int(sum(chart.source_faces for chart in self.rejected)),
            "kept": [chart.to_report() for chart in self.kept],
            "rejected": [chart.to_report() for chart in self.rejected],
        }


def construct_disk_charts(
    vertices: np.ndarray,
    faces: np.ndarray,
    gate: ChartQualityGate | None = None,
) -> ChartConstructionResult:
    """Split a repaired mesh into face components and gate disk charts."""
    gate = gate or ChartQualityGate()
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    kept: list[Chart] = []
    rejected: list[RejectedChart] = []

    for component_id, source_face_ids in enumerate(face_components(faces)):
        source_faces = faces[source_face_ids]
        source_vertex_ids, local_faces = local_faces_from_global(source_faces)
        chart_vertices = vertices[source_vertex_ids]
        analysis = analyze_chart(chart_vertices, local_faces).to_dict()
        reasons = _rejection_reasons(analysis, gate)
        if reasons:
            rejected.append(
                RejectedChart(
                    component_id=component_id,
                    vertices=chart_vertices,
                    faces=local_faces,
                    source_vertex_ids=source_vertex_ids,
                    source_face_ids=source_face_ids,
                    source_faces=int(source_face_ids.size),
                    source_vertices=int(source_vertex_ids.size),
                    reasons=reasons,
                    analysis=analysis,
                )
            )
            continue
        kept.append(
            Chart(
                chart_id=len(kept),
                vertices=chart_vertices,
                faces=local_faces,
                source_vertex_ids=source_vertex_ids,
                source_face_ids=source_face_ids,
                analysis=analysis,
            )
        )

    return ChartConstructionResult(kept=kept, rejected=rejected, gate=gate)


def _rejection_reasons(analysis: dict, gate: ChartQualityGate) -> list[str]:
    reasons = []
    if analysis["status"] != VALID_DISK:
        reasons.append(f"status:{analysis['status']}")
    if analysis["faces"] < gate.min_faces:
        reasons.append(f"too_few_faces:{analysis['faces']}<{gate.min_faces}")
    if analysis["max_aspect_ratio"] > gate.max_aspect_ratio:
        reasons.append(
            f"extreme_sliver:{analysis['max_aspect_ratio']:.6g}>{gate.max_aspect_ratio:.6g}"
        )
    min_area = float(analysis["min_area"])
    if 0.0 <= min_area < gate.min_area:
        reasons.append(f"near_zero_area:{min_area:.6g}<{gate.min_area:.6g}")
    return reasons
