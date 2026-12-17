using System.Collections.Generic;
using UnityEngine;
using System.Text;

#if UNITY_EDITOR
using UnityEditor;
#endif

public static class VoronoiHelper
{
    
    // --- Live diagnostics from the last draw (readable by the legend if you want) ---
    public static int LastMismatchCount { get; private set; }   // agents whose applied target != Voronoi recommendation
    public static int LastUnassignedCount { get; private set; } // agents with no applied target (-1)
 
    // Nearest target (XZ) per UAV position. Kept for the no-SwarmManager fallback path only.
    public static string LastReport = "";
    private static float _nextLogTime = 0f;
     private const float LogInterval = 1.0f;  
    
    // Returns the index of the nearest target for each UAV position (simple Voronoi)
    public static int[] ComputeVoronoiAssignments(List<Vector3> uavPositions, List<Transform> targets, float[] weights = null)
    {
        int[] result = new int[uavPositions.Count];
        for (int i = 0; i < uavPositions.Count; i++)
        {
            Vector3 pos = uavPositions[i];
            float bestDist = float.MaxValue;
            int bestIdx = -1;
            for (int t = 0; t < targets.Count; t++)
            {
                if (targets[t] == null) continue;
                float d = Vector2.SqrMagnitude(new Vector2(pos.x - targets[t].position.x, pos.z - targets[t].position.z));
                if (weights != null && t < weights.Length) d -= weights[t]; // power diagram adjustment
                if (d < bestDist) { bestDist = d; bestIdx = t; }
            }
            result[i] = bestIdx;
        }
        return result;
    }

    //tie both the solid line and the ground disk color directly to whatever PPO (ppoTargetIdx) decides.Because both of these use ppoTargetIdx, whenever PPO overrides the system and chooses a different target, both the connection line and the ground disk color shift together to match PPO's new choice.
    /*public static void DrawVoronoiVisualization(List<Vector3> uavPositions,List<Transform> targets, int[] assignments = null)
    {
        if (uavPositions == null || targets == null) return;
        if (targets.Count == 0 || uavPositions.Count == 0) return;

        // --- Draw target spheres ---
        Gizmos.color = Color.yellow;
        foreach (var t in targets)
        {
            if (t == null) continue;
            Gizmos.DrawSphere(t.position, 1.0f);
#if UNITY_EDITOR
            Handles.Label(t.position + Vector3.up * 1.5f, $"Target {targets.IndexOf(t)}");
#endif
        }

        // --- Find SwarmManager & Voronoi System for PPO vs Voronoi comparison ---
        SwarmManager swarmManager = Object.FindFirstObjectByType<SwarmManager>();
        VoronoiTargetAssignment voronoiSystem = swarmManager != null ? swarmManager.GetComponent<VoronoiTargetAssignment>() : null;
        PIEAS_UAV[] allUAVs = swarmManager != null ? swarmManager.allUAVs.ToArray() : null;

        // --- Draw UAV → target lines ---
        if (assignments == null)
            assignments = ComputeVoronoiAssignments(uavPositions, targets);

        for (int i = 0; i < uavPositions.Count; i++)
        {
            int ppoTargetIdx = assignments[i]; // What PPO / CurrentTargetIndex chose
            if (ppoTargetIdx < 0 || ppoTargetIdx >= targets.Count) continue;

            PIEAS_UAV uav = (allUAVs != null && i < allUAVs.Length) ? allUAVs[i] : null;
            int voronoiTargetIdx = -1;

            if (voronoiSystem != null && uav != null)
            {
                voronoiTargetIdx = voronoiSystem.GetVoronoiTargetForAgent(uav);
            }

            // 1️⃣ SOLID LINE: What PPO actually decided to go to
            Gizmos.color = SwarmVisualDebug.TargetColor(ppoTargetIdx);
            Gizmos.DrawLine(uavPositions[i], targets[ppoTargetIdx].position);

            // 2️⃣ OVERRIDE INDICATOR: If PPO disagreed with Voronoi, show what Voronoi wanted!
            if (voronoiTargetIdx >= 0 && voronoiTargetIdx < targets.Count && voronoiTargetIdx != ppoTargetIdx)
            {
                Color voronoiColor = SwarmVisualDebug.TargetColor(voronoiTargetIdx);
                Gizmos.color = new Color(voronoiColor.r, voronoiColor.g, voronoiColor.b, 0.4f); // Faded alpha
                
                // Draw a short indicator ray pointing toward the geometric Voronoi target
                Vector3 dirToVoronoi = (targets[voronoiTargetIdx].position - uavPositions[i]).normalized;
                Gizmos.DrawRay(uavPositions[i], dirToVoronoi * 4f); 

#if UNITY_EDITOR
                // Floating debug label showing the disagreement
                Handles.color = Color.white;
                Handles.Label(uavPositions[i] + Vector3.up * 0.8f, $"PPO:{ppoTargetIdx} (Vor:{voronoiTargetIdx})");
#endif
            }

#if UNITY_EDITOR
            Color dc = SwarmVisualDebug.TargetColor(ppoTargetIdx);
            Handles.color = new Color(dc.r, dc.g, dc.b, 0.1f);
            Handles.DrawSolidDisc(uavPositions[i], Vector3.up, 4f);
#endif
        }
    }*/

    /// <summary>
    /// DISK  (ground territory) = each agent's VORONOI recommendation  -> GetVoronoiTargetForAgent
    /// LINE  (actual steering)  = each agent's APPLIED assignment      -> GetUAVTarget  ("PPO")
    /// When those two disagree, a faded ray points to what Voronoi wanted, plus a terse label.
    /// A summary above Target 0 shows the total mismatch/unassigned count.
    ///
    /// NOTE: the applied target is read straight from SwarmManager (GetUAVTarget), NOT from the
    /// nearest-target fallback. That is the value that actually drives movement, so a colored
    /// LINE that matches the DISK means the agent is heading to its Voronoi-assigned target.
    /// </summary>


    //The ground disc color under each drone will now stay permanently painted in Voronoi's assigned color zone, providing a stable spatial territory map.
    //The solid connection line will still update dynamically to show what PPO is doing. If PPO wanders into another zone, the line changes color to match PPO's choice while the ground disc exposes the underlying Voronoi mismatch.
    public static void DrawVoronoiVisualization(List<Vector3> uavPositions, List<Transform> targets, int[] assignments = null)
    {
        LastMismatchCount = 0;
        LastUnassignedCount = 0;
        StringBuilder sb = new StringBuilder();

        if (uavPositions == null || targets == null) return;
        if (targets.Count == 0 || uavPositions.Count == 0) return;

                // --- Target markers: colored BY INDEX so they match SwarmManager's wire spheres ---
        for (int t = 0; t < targets.Count; t++)
        {
            if (targets[t] == null) continue;
            Gizmos.color = SwarmVisualDebug.TargetColor(t);
            Gizmos.DrawSphere(targets[t].position, 1.0f);
#if UNITY_EDITOR
            Handles.color = SwarmVisualDebug.TargetColor(t);
            Handles.Label(targets[t].position + Vector3.up * 1.5f, $"Target {t}");
#endif
        }

        SwarmManager sm = Object.FindFirstObjectByType<SwarmManager>();
        VoronoiTargetAssignment voro = sm != null ? sm.GetComponent<VoronoiTargetAssignment>() : null;

        // -------- PRIMARY PATH: real per-agent data from SwarmManager --------
        if (sm != null && sm.allUAVs != null && sm.allUAVs.Count > 0)
        {
            foreach (var uav in sm.allUAVs)
            {
                if (uav == null || uav.UAV == null) continue;
                Vector3 p = uav.UAV.position;

                //int appliedIdx = uav.CurrentTargetIndex;                     // PPO's LIVE choice (matches voronoi_alignment metric)
                int appliedIdx = (uav is PIEAS_UAV_LEARNER learner)
                    ? learner.CurrentTargetIndex
                    : sm.GetUAVTarget(uav);
                int voroIdx    = voro != null ? voro.GetVoronoiTargetForAgent(uav) : -1;

                // DISK = Voronoi territory (fall back to applied, then gray)
                int diskIdx = (voroIdx >= 0 && voroIdx < targets.Count) ? voroIdx : appliedIdx;
#if UNITY_EDITOR
                if (diskIdx >= 0 && diskIdx < targets.Count)
                {
                    Color vc = SwarmVisualDebug.TargetColor(diskIdx);
                    Handles.color = new Color(vc.r, vc.g, vc.b, 0.15f);
                }
                else
                {
                    Handles.color = new Color(0.5f, 0.5f, 0.5f, 0.15f); // unassigned territory
                }
                Handles.DrawSolidDisc(p, Vector3.up, 4f);
#endif

                // LINE = applied ("PPO") target
                if (appliedIdx >= 0 && appliedIdx < targets.Count && targets[appliedIdx] != null)
                {
                    Gizmos.color = SwarmVisualDebug.TargetColor(appliedIdx);
                    Gizmos.DrawLine(p, targets[appliedIdx].position);
                }
                else
                {
                    LastUnassignedCount++;
                    sb.AppendLine($"  {uav.name}: PPO=unassigned, Voro=Target{voroIdx}");
                    Gizmos.color = Color.gray;
                    Gizmos.DrawWireSphere(p, 1.0f);
#if UNITY_EDITOR
                    Handles.color = Color.gray;
                    Handles.Label(p + Vector3.up * 0.8f, "unassigned");
#endif
                    continue;
                }

                // MISMATCH: applied target != Voronoi recommendation
                if (voroIdx >= 0 && voroIdx < targets.Count && voroIdx != appliedIdx && targets[voroIdx] != null)
                {
                    LastMismatchCount++;
                    sb.AppendLine($"  {uav.name}: PPO=Target{appliedIdx}, Voro=Target{voroIdx}");
                    Color vc = SwarmVisualDebug.TargetColor(voroIdx);
                    Gizmos.color = new Color(vc.r, vc.g, vc.b, 0.4f);
                    Vector3 dirToVoronoi = (targets[voroIdx].position - p).normalized;
                    Gizmos.DrawRay(p, dirToVoronoi * 4f);
#if UNITY_EDITOR
                    Handles.color = Color.white;
                    Handles.Label(p + Vector3.up * 0.8f, $"PPO:{appliedIdx} (Vor:{voroIdx})");
#endif
                }
            }
        }
        // -------- FALLBACK PATH: no SwarmManager, use positions + nearest --------
        else if (uavPositions != null && uavPositions.Count > 0)
        {
            int[] a = assignments ?? ComputeVoronoiAssignments(uavPositions, targets);
            for (int i = 0; i < uavPositions.Count; i++)
            {
                int idx = a[i];
                if (idx < 0 || idx >= targets.Count || targets[idx] == null) continue;
                Color c = SwarmVisualDebug.TargetColor(idx);
                Gizmos.color = c;
                Gizmos.DrawLine(uavPositions[i], targets[idx].position);
#if UNITY_EDITOR
                Handles.color = new Color(c.r, c.g, c.b, 0.15f);
                Handles.DrawSolidDisc(uavPositions[i], Vector3.up, 4f);
#endif
            }
        }
        // --- Console text report (throttled to once/second, play mode only) ---
        string header = $"[Voronoi] mismatches {LastMismatchCount} | unassigned {LastUnassignedCount}";
        LastReport = (LastMismatchCount == 0 && LastUnassignedCount == 0)
            ? header + "  (all agents on their Voronoi target)"
            : header + "\n" + sb.ToString().TrimEnd();

        if (Application.isPlaying && Time.realtimeSinceStartup >= _nextLogTime)
        {
            _nextLogTime = Time.realtimeSinceStartup + LogInterval;
            if (LastMismatchCount > 0 || LastUnassignedCount > 0)
                Debug.Log(LastReport);
        }
#if UNITY_EDITOR
        // --- swarm-level summary above the first available target ---
        Transform anchor = null;
        for (int t = 0; t < targets.Count; t++) { if (targets[t] != null) { anchor = targets[t]; break; } }
        if (anchor != null)
        {
            Handles.color = LastMismatchCount == 0 ? Color.green : Color.magenta;
            string msg = LastMismatchCount == 0
                ? "Voronoi: all agents on their assigned target"
                : $"Voronoi mismatches: {LastMismatchCount}";
            if (LastUnassignedCount > 0) msg += $"  |  unassigned: {LastUnassignedCount}";
            Handles.Label(anchor.position + Vector3.up * 3.0f, msg);
        }
#endif
    }
}









    /*public static void DrawVoronoiVisualization(
        List<Vector3> uavPositions,
        List<Transform> targets,
        int[] assignments = null)
    {
        if (uavPositions == null || targets == null) return;
        if (targets.Count == 0 || uavPositions.Count == 0) return;

        // --- Draw target spheres ---
        Gizmos.color = Color.yellow;
        foreach (var t in targets)
        {
            if (t == null) continue;
            Gizmos.DrawSphere(t.position, 1.0f);
#if UNITY_EDITOR
            Handles.Label(t.position + Vector3.up * 1.5f, $"Target {targets.IndexOf(t)}");
#endif
        }

        // --- Draw UAV → target lines ---
        if (assignments == null)
            assignments = ComputeVoronoiAssignments(uavPositions, targets);

        //Color[] palette = { Color.red, Color.green, Color.blue, Color.cyan, Color.magenta, Color.yellow };

        for (int i = 0; i < uavPositions.Count; i++)
        {
            int idx = assignments[i];
            if (idx < 0 || idx >= targets.Count) continue;

            //Gizmos.color = palette[idx % palette.Length];
            //Gizmos.DrawLine(uavPositions[i], targets[idx].position);


            Gizmos.color = SwarmVisualDebug.TargetColor(idx);
            Gizmos.DrawLine(uavPositions[i], targets[idx].position);

#if UNITY_EDITOR
            /*Handles.color = new Color(palette[idx % palette.Length].r,
                                      palette[idx % palette.Length].g,
                                      palette[idx % palette.Length].b, 0.1f);
            Handles.DrawSolidDisc(uavPositions[i], Vector3.up, 4f);*/

            /*Color dc = SwarmVisualDebug.TargetColor(idx);
            Handles.color = new Color(dc.r, dc.g, dc.b, 0.1f);
            Handles.DrawSolidDisc(uavPositions[i], Vector3.up, 4f);
#endif
        }
    }*/
