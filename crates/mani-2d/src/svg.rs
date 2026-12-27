use peniko::{BlendMode, Brush, Fill};
use vello::kurbo::{Affine, Shape, Stroke};
use vello_svg::RenderSink;

use crate::error::Error2D;

// Bridges vello_svg 0.12's backend-agnostic RenderSink to vello 0.10's Scene
// without pulling a duplicate vello 0.12 / wgpu 30 dependency tree.
struct VelloSceneSink<'a>(&'a mut vello::Scene);

impl RenderSink for VelloSceneSink<'_> {
    fn push_layer(
        &mut self,
        blend: impl Into<BlendMode>,
        alpha: f32,
        transform: Affine,
        shape: &impl Shape,
    ) {
        self.0
            .push_layer(Fill::NonZero, blend, alpha, transform, shape);
    }

    fn pop_layer(&mut self) {
        self.0.pop_layer();
    }

    fn fill(
        &mut self,
        fill: Fill,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        shape: &impl Shape,
    ) {
        self.0
            .fill(fill, transform, brush, Some(brush_transform), shape);
    }

    fn stroke(
        &mut self,
        stroke: &Stroke,
        transform: Affine,
        brush: &Brush,
        brush_transform: Affine,
        shape: &impl Shape,
    ) {
        self.0
            .stroke(stroke, transform, brush, Some(brush_transform), shape);
    }
}

/// Parses an SVG string into a [`vello_svg::usvg::Tree`] with default options.
pub fn parse_svg(svg: &str) -> Result<vello_svg::usvg::Tree, Error2D> {
    parse_svg_with_options(svg, &vello_svg::usvg::Options::default())
}

/// Parses an SVG string into a [`vello_svg::usvg::Tree`] with explicit `usvg` options.
pub fn parse_svg_with_options(
    svg: &str,
    options: &vello_svg::usvg::Options<'_>,
) -> Result<vello_svg::usvg::Tree, Error2D> {
    Ok(vello_svg::usvg::Tree::from_str(svg, options).map_err(vello_svg::Error::from)?)
}

/// Appends a parsed [`vello_svg::usvg::Tree`] into `scene` with `transform`.
pub fn append_svg_tree(scene: &mut vello::Scene, tree: &vello_svg::usvg::Tree, transform: Affine) {
    let mut sink = VelloSceneSink(scene);
    vello_svg::append_tree_with_transform(&mut sink, tree, transform);
}

/// Parses an SVG string and appends it into `scene` with `transform`.
pub fn append_svg(scene: &mut vello::Scene, svg: &str, transform: Affine) -> Result<(), Error2D> {
    let tree = parse_svg(svg)?;
    append_svg_tree(scene, &tree, transform);
    Ok(())
}

/// Renders a parsed [`vello_svg::usvg::Tree`] into a new [`vello::Scene`].
pub fn render_svg_tree(tree: &vello_svg::usvg::Tree) -> vello::Scene {
    let mut scene = vello::Scene::new();
    append_svg_tree(&mut scene, tree, Affine::IDENTITY);
    scene
}

/// Parses an SVG string and renders it into a new [`vello::Scene`].
pub fn render_svg(svg: &str) -> Result<vello::Scene, Error2D> {
    let tree = parse_svg(svg)?;
    Ok(render_svg_tree(&tree))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
        <rect x="2" y="2" width="28" height="28" rx="4" fill="#3366ff" stroke="#ffffff" stroke-width="2"/>
    </svg>"##;

    #[test]
    fn parse_and_append_svg_populates_vello_scene() -> Result<(), Box<dyn std::error::Error>> {
        let scene = render_svg(SAMPLE_SVG)?;
        assert!(!scene.encoding().is_empty());

        let mut target = vello::Scene::new();
        append_svg(&mut target, SAMPLE_SVG, Affine::translate((10.0, 20.0)))?;
        assert!(!target.encoding().is_empty());
        Ok(())
    }

    #[test]
    fn invalid_svg_returns_error() {
        let result = parse_svg("<svg><unclosed");
        assert!(matches!(result, Err(Error2D::Svg(_))));
    }
}
