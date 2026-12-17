using UnityEngine;

/// <summary>
/// Central switchboard + on-screen legend for every debug visual in the swarm scene.
///
/// TWO PARTS:
///   1. SwarmVisualDebug  — a static class of ON/OFF flags + the shared target palette.
///                          Other scripts read these instead of hardcoding their own.
///   2. SwarmVisualLegend — a MonoBehaviour. Drop it on ONE object in the scene.
///                          It draws a color key on screen and lets you toggle each
///                          layer with number keys (1-6) at runtime.
///
/// WHY: your draws are spread across PIEAS_UAV, VisualizerUtils, SwarmManager,
/// VoronoiTargetAssignment and TargetPositionRandomizer, each with its own colors.
/// This makes the scene readable: one legend, one palette, per-layer toggles.
///
/// To make the toggles actually gate the existing draws, wrap the relevant
/// Debug.Draw / Gizmos calls in the guards shown in the comment block at the bottom.
/// </summary>
public static class SwarmVisualDebug
{
    // ---- Per-layer master switches (flip these; the guards below read them) ----
    public static bool ShowHeadingRays   = true;  // PIEAS_UAV: blue forward ray
    public static bool ShowAimRays        = true;  // PIEAS_UAV: red ray to currentTarget
    public static bool ShowCommLinks      = true;  // VisualizerUtils: green/red UAV-UAV lines
    public static bool ShowAssignments    = true;  // SwarmManager: target rings + assignment lines
    public static bool ShowVoronoi        = true;  // VoronoiTargetAssignment: cell lines
    public static bool ShowTargetMotion   = true;  // TargetPositionRandomizer: dest/velocity/waypoints

    // ---- Single source of truth for the target palette ----
    // Matches the arrays currently duplicated in SwarmManager.GetTargetColor
    // and VoronoiTargetAssignment.GetColorForTarget. Point those at this instead.
    private static readonly Color[] Palette =
    {
        Color.red, Color.blue, Color.green, Color.yellow,
        Color.cyan, Color.magenta, new Color(1f, 0.5f, 0f)
    };

    /// <summary>Cluster color for a given target index (identity color).</summary>
    public static Color TargetColor(int targetIndex)
    {
        if (targetIndex < 0) return Color.gray;
        return Palette[targetIndex % Palette.Length];
    }

    public static int PaletteSize => Palette.Length;
}
