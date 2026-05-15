#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageStatus {
    Ok,
    Warning,
    Failed,
}

impl StageStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            StageStatus::Ok => "ok",
            StageStatus::Warning => "warning",
            StageStatus::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StageReport {
    pub name: String,
    pub status: StageStatus,
    pub notes: Vec<String>,
}

impl StageReport {
    pub fn new(name: impl Into<String>, status: StageStatus) -> Self {
        Self {
            name: name.into(),
            status,
            notes: Vec::new(),
        }
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"name\":\"{}\",\"status\":\"{}\",\"notes\":[{}]}}",
            escape_json(&self.name),
            self.status.as_str(),
            json_string_array(&self.notes)
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PipelineReport {
    pub status: StageStatus,
    pub input_faces: usize,
    pub output_faces: usize,
    pub flipped_uv_triangles: usize,
    pub coverage_ratio: f64,
    pub atlas_occupancy: f64,
    pub stages: Vec<StageReport>,
    pub notes: Vec<String>,
}

impl PipelineReport {
    pub fn ok(input_faces: usize, output_faces: usize) -> Self {
        let coverage_ratio = if input_faces == 0 {
            0.0
        } else {
            output_faces as f64 / input_faces as f64
        };

        Self {
            status: StageStatus::Ok,
            input_faces,
            output_faces,
            flipped_uv_triangles: 0,
            coverage_ratio,
            atlas_occupancy: 0.0,
            stages: Vec::new(),
            notes: Vec::new(),
        }
    }

    pub fn with_stage(mut self, stage: StageReport) -> Self {
        if matches!(stage.status, StageStatus::Failed) {
            self.status = StageStatus::Failed;
        } else if matches!(stage.status, StageStatus::Warning)
            && matches!(self.status, StageStatus::Ok)
        {
            self.status = StageStatus::Warning;
        }
        self.stages.push(stage);
        self
    }

    pub fn to_json(&self) -> String {
        let stages = self
            .stages
            .iter()
            .map(StageReport::to_json)
            .collect::<Vec<_>>()
            .join(",");
        format!(
            concat!(
                "{{",
                "\"status\":\"{}\",",
                "\"input_faces\":{},",
                "\"output_faces\":{},",
                "\"flipped_uv_triangles\":{},",
                "\"coverage_ratio\":{},",
                "\"atlas_occupancy\":{},",
                "\"stages\":[{}],",
                "\"notes\":[{}]",
                "}}"
            ),
            self.status.as_str(),
            self.input_faces,
            self.output_faces,
            self.flipped_uv_triangles,
            finite_json_number(self.coverage_ratio),
            finite_json_number(self.atlas_occupancy),
            stages,
            json_string_array(&self.notes)
        )
    }
}

pub fn escape_json(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => out.push_str(&format!("\\u{:04x}", ch as u32)),
            ch => out.push(ch),
        }
    }
    out
}

pub fn finite_json_number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".to_string()
    }
}

fn json_string_array(values: &[String]) -> String {
    values
        .iter()
        .map(|value| format!("\"{}\"", escape_json(value)))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_json_strings() {
        assert_eq!(escape_json("a\"b\\c"), "a\\\"b\\\\c");
    }

    #[test]
    fn serializes_pipeline_report() {
        let report = PipelineReport::ok(2, 2)
            .with_stage(StageReport::new("topology", StageStatus::Ok).with_note("ready"));
        let json = report.to_json();
        assert!(json.contains("\"status\":\"ok\""));
        assert!(json.contains("\"topology\""));
    }
}
