using UnityEngine;
using System.Text;
using System.IO;
using System.Linq;

/// <summary>
/// TestLayoutLogger (with velocities). Logs UAV/target POSITION and VELOCITY for the
/// offline Voronoi sensitivity study, independent of the SwarmManager (works when it's
/// inactive during the decentralized test run).
///
/// UAVs   : matched by PIEAS_UAV_LEARNER component. Velocity from Rigidbody.linearVelocity.
/// Targets: matched by exact names Target1..Target4. Velocity computed from the
///          TargetPositionRandomizer's public targetDestination + moveSpeed.
///
/// CSV FORMAT (one row per UAV/target per snapshot):
///   layoutId,kind,x,z,vx,vz
///
/// USAGE: attach to any ACTIVE GameObject. Set csvPath + maxLayouts. DELETE any old CSV
/// first. Play with the trained model in inference. Verify Console: "uavs=16, targets=4".
/// </summary>
public class TestLayoutLogger : MonoBehaviour
{
    [Header("Output")]
    [SerializeField] private string csvPath = @"C:\Users\Sahar Shah\Desktop\sensitivity\layouts.csv";

    [Header("Logging")]
    [SerializeField] private int maxLayouts = 30;
    [SerializeField] private float logIntervalSeconds = 3f;

    [Header("Target names (exact)")]
    [SerializeField] private string[] targetNames = { "Target1", "Target2", "Target3", "Target4" };

    private int count = 0;
    private float nextLog = 0f;
    private bool diagPrinted = false;

    void Update()
    {
        if (count >= maxLayouts) return;
        if (Time.time < nextLog) return;
        nextLog = Time.time + logIntervalSeconds;

        var learners = GameObject.FindObjectsOfType<PIEAS_UAV_LEARNER>();
        var allT = GameObject.FindObjectsOfType<Transform>();
        var targets = allT.Where(t => targetNames.Contains(t.name)).ToArray();

        if (!diagPrinted)
        {
            diagPrinted = true;
            Debug.Log($"[DIAG] PIEAS_UAV_LEARNER found: {learners.Length}");
            Debug.Log($"[DIAG] Targets matched: {targets.Length} ({string.Join(",", targets.Select(t=>t.name))})");
        }

        if (learners.Length == 0 || targets.Length == 0) return;

        var sb = new StringBuilder();

        foreach (var lr in learners)
        {
            Transform tr = (lr.UAV != null) ? lr.UAV : lr.transform;
            Vector3 p = tr.position;
            // UAV velocity from its Rigidbody
            Rigidbody rb = tr.GetComponent<Rigidbody>() ?? tr.GetComponentInParent<Rigidbody>();
            Vector3 v = rb != null ? rb.linearVelocity : Vector3.zero;
            sb.AppendLine($"{count},uav,{p.x:F3},{p.z:F3},{v.x:F3},{v.z:F3}");
        }

        foreach (var t in targets)
        {
            Vector3 p = t.position;
            // Target velocity: direction toward its destination * moveSpeed (from randomizer public fields)
            Vector3 v = Vector3.zero;
            var rnd = t.GetComponent<TargetPositionRandomizer>();
            if (rnd != null)
            {
                Vector3 dir = (rnd.targetDestination - t.position);
                if (dir.sqrMagnitude > 0.0001f)
                    v = dir.normalized * rnd.moveSpeed;
            }
            sb.AppendLine($"{count},target,{p.x:F3},{p.z:F3},{v.x:F3},{v.z:F3}");
        }

        try
        {
            string dir = Path.GetDirectoryName(csvPath);
            if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir)) Directory.CreateDirectory(dir);
            File.AppendAllText(csvPath, sb.ToString());
            count++;
            Debug.Log($"[TestLayoutLogger] Logged layout {count}/{maxLayouts}  (uavs={learners.Length}, targets={targets.Length})");
        }
        catch (System.Exception e) { Debug.LogWarning($"[TestLayoutLogger] write failed: {e.Message}"); }
    }
}
