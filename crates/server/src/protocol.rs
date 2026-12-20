//! The viewer protocol (a §12 choice): JSON text messages over one WebSocket, `/ws`. JSON needs no decoder in
//! the browser and can be read in its developer tools; frames carry aggregates and samples only (§10 rule 5),
//! so their size does not grow with the network.
//!
//! Server to client:
//! - `hello`, once on connect: the model, its populations, the sampled neurons (indexed by sample id, with
//!   visual-field positions or `null`), every provenance entry, the scenarios and conditions (unbuilt ones
//!   `"available": false`), the latency definition and windows with their sources, statuses and notes, and
//!   the visual field the retina covers.
//! - `frame`, once per batch: model time, whether the engine is playing, the rate of each population over the
//!   batch, sampled spikes as `[sample_id, t_ms]`, how many spike records the GPU dropped, requested and
//!   achieved speed, latencies since the latest flash, and that flash (`null` before the first). A frame
//!   without spikes also follows `hello` and every control, so each viewer shows the current state, paused
//!   or not.
//! - `error`: a rejected control message, or the engine failing.
//!
//! Client to server: `{"type":"play"}`, `{"type":"pause"}`, `{"type":"speed","value":…}`, `{"type":"reset"}`
//! and `{"type":"flash","az_deg":…,"el_deg":…,"width_deg":…,"length_deg":…,"orientation_deg":…,
//! "contrast":…,"duration_ms":…}`. [`parse_control`] lists the accepted ranges.

use brain_engine::stim::Bar;
use serde::Deserialize;

/// A control message from a viewer, already validated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Control {
    Play,
    Pause,
    Speed(f64),
    Flash(Bar),
    Reset,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
enum Raw {
    Play,
    Pause,
    Reset,
    Speed {
        value: f64,
    },
    Flash {
        az_deg: f64,
        el_deg: f64,
        width_deg: f64,
        length_deg: f64,
        orientation_deg: f64,
        contrast: f64,
        duration_ms: f64,
    },
}

/// Parses and validates one client message: the trust boundary. Every number must be finite; speed in
/// [1e-4, 1]; bar width and length in (0, 40]°; azimuth and elevation in [−90, 90]°; contrast in [0, 1];
/// duration in (0, 2000] ms. An unknown type or field is an error.
pub fn parse_control(text: &str) -> Result<Control, String> {
    let raw: Raw = serde_json::from_str(text).map_err(|e| format!("bad message: {e}"))?;
    let within = |name: &str, v: f64, lo: f64, hi: f64, open_lo: bool| {
        if v.is_finite() && v <= hi && (v > lo || (!open_lo && v == lo)) {
            Ok(v)
        } else {
            Err(format!(
                "{name} {v} is outside {}{lo}, {hi}]",
                if open_lo { "(" } else { "[" }
            ))
        }
    };
    Ok(match raw {
        Raw::Play => Control::Play,
        Raw::Pause => Control::Pause,
        Raw::Reset => Control::Reset,
        Raw::Speed { value } => Control::Speed(within("speed", value, 1e-4, 1.0, false)?),
        Raw::Flash {
            az_deg,
            el_deg,
            width_deg,
            length_deg,
            orientation_deg,
            contrast,
            duration_ms,
        } => Control::Flash(Bar {
            az_deg: within("az_deg", az_deg, -90.0, 90.0, false)? as f32,
            el_deg: within("el_deg", el_deg, -90.0, 90.0, false)? as f32,
            width_deg: within("width_deg", width_deg, 0.0, 40.0, true)? as f32,
            length_deg: within("length_deg", length_deg, 0.0, 40.0, true)? as f32,
            orientation_deg: within("orientation_deg", orientation_deg, -360.0, 360.0, false)?
                as f32,
            contrast: within("contrast", contrast, 0.0, 1.0, false)? as f32,
            duration_ms: within("duration_ms", duration_ms, 0.0, 2000.0, true)? as f32,
        }),
    })
}

/// An `error` message.
pub fn error_message(message: &str) -> String {
    serde_json::json!({"type": "error", "message": message}).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLASH: &str = r#"{"type":"flash","az_deg":5,"el_deg":0,"width_deg":1,"length_deg":10,"orientation_deg":0,"contrast":1,"duration_ms":100}"#;

    #[test]
    fn parse_control_accepts_valid_messages() {
        assert_eq!(parse_control(r#"{"type":"play"}"#), Ok(Control::Play));
        assert_eq!(parse_control(r#"{"type":"pause"}"#), Ok(Control::Pause));
        assert_eq!(
            parse_control(r#"{"type":"speed","value":0.01}"#),
            Ok(Control::Speed(0.01))
        );
        assert_eq!(parse_control(r#"{"type":"reset"}"#), Ok(Control::Reset));
        assert_eq!(
            parse_control(FLASH),
            Ok(Control::Flash(Bar {
                az_deg: 5.0,
                el_deg: 0.0,
                width_deg: 1.0,
                length_deg: 10.0,
                orientation_deg: 0.0,
                contrast: 1.0,
                duration_ms: 100.0,
            }))
        );
    }

    #[test]
    fn parse_control_rejects_out_of_range() {
        for bad in [
            r#"{"type":"speed","value":0}"#,
            r#"{"type":"speed","value":NaN}"#,
            r#"{"type":"speed","value":2.0}"#,
            r#"{"type":"speed","value":1e400}"#,
            &FLASH.replace(r#""contrast":1"#, r#""contrast":1.5"#),
            &FLASH.replace(r#""width_deg":1"#, r#""width_deg":0"#),
            &FLASH.replace(r#""az_deg":5"#, r#""az_deg":500"#),
            &FLASH.replace(r#""duration_ms":100"#, r#""duration_ms":5000"#),
            r#"{"type":"teleport"}"#,
            "not json",
        ] {
            assert!(parse_control(bad).is_err(), "{bad}");
        }
    }
}
