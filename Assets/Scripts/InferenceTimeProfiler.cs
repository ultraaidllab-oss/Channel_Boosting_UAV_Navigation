using System.Diagnostics;
using System.Globalization;
using System.IO;
using UnityEngine;
using Unity.MLAgents;
using Debug = UnityEngine.Debug;

/// <summary>
/// COMPUTATIONAL-COST / INFERENCE-TIME profiler for the ablation study.
///
/// Measures mean wall-clock time per environment control step during INFERENCE, which is the
/// "computational cost" a reviewer asks for. Comparable across configs: does the full framework
/// (two policies + LSTM + IM) cost more per step than plain IPPO?
///
/// IMPORTANT — measurement validity:
///   * Run at Time.timeScale = 1. Timing at timeScale > 1 measures compressed time and is
///     MEANINGLESS. This script forces timeScale = 1 and warns if changed.
///   * Minimise rendering (small Game view, or run a -nographics build) so you measure compute,
///     not graphics. Report the hardware used.
///   * Warmup steps are skipped (JIT / Barracuda cache warmup) so the mean is steady-state.
///
/// It records per-step wall time; divide by agent count for per-agent inference time, and
/// 1000/ms for decisions-per-second. Writes ONE summary row per run to CSV.
///
/// USAGE: attach to ONE active GameObject. Set label per config + seed. Run inference at
/// timeScale=1 (rendering minimised). It logs the summary after 'measureSteps' and writes CSV.
/// Do NOT run this together with the metrics logger's timeScale=5 setting — run timing separately
/// at timeScale=1.
/// </summary>
public class InferenceTimeProfiler : MonoBehaviour
{
    [Header("Output")]
    [SerializeField] private string label = "full";
    [SerializeField] private string csvFolder = @"C:\Users\Sahar Shah\Desktop\main_11\test_results";
    [SerializeField] private int seed = 0;

    [Header("Measurement")]
    [Tooltip("Steps to skip before measuring (warmup: JIT + Barracuda cache).")]
    [SerializeField] private int warmupSteps = 200;
    [Tooltip("Steps to measure the mean over.")]
    [SerializeField] private int measureSteps = 2000;
    [Tooltip("Expected agent count, for per-agent timing. Auto-detected if left 0.")]
    [SerializeField] private int agentCount = 0;

    private readonly Stopwatch _sw = new Stopwatch();
    private double _sumMs = 0.0;
    private double _sumSqMs = 0.0;    // for std
    private int _measured = 0;
    private int _stepIndex = 0;
    private bool _done = false;
    private bool _timingActive = false;

    void Start()
    {
        if (Mathf.Abs(Time.timeScale - 1f) > 0.001f)
        {
            Debug.LogWarning($"[InferenceTimeProfiler] Time.timeScale={Time.timeScale}. Forcing to 1 " +
                             $"— timing is only valid at timeScale=1.");
            Time.timeScale = 1f;
        }
        if (agentCount <= 0)
        {
            var learners = GameObject.FindObjectsOfType<PIEAS_UAV_LEARNER>();
            agentCount = Mathf.Max(1, learners.Length);
        }
        Debug.Log($"[InferenceTimeProfiler] label={label} agents={agentCount} warmup={warmupSteps} measure={measureSteps} (timeScale={Time.timeScale})");
    }

    // FixedUpdate runs once per physics/decision step (AcademyFixedUpdateStepper drives agent steps here).
    void FixedUpdate()
    {
        if (_done) return;

        // close the previous interval's timing
        if (_timingActive)
        {
            _sw.Stop();
            _stepIndex++;
            if (_stepIndex > warmupSteps)
            {
                double ms = _sw.Elapsed.TotalMilliseconds;
                _sumMs += ms;
                _sumSqMs += ms * ms;
                _measured++;
                if (_measured >= measureSteps) { Finish(); return; }
            }
        }

        // start timing the next step interval
        _sw.Restart();
        _timingActive = true;
    }

    private void Finish()
    {
        _done = true;
        double mean = _sumMs / _measured;
        double var = (_sumSqMs / _measured) - (mean * mean);
        double std = var > 0 ? System.Math.Sqrt(var) : 0.0;
        double perAgent = mean / agentCount;
        double decisionsPerSec = mean > 0 ? 1000.0 / mean : 0.0;

        Debug.Log($"[InferenceTimeProfiler][{label}] " +
                  $"per-step = {mean:F4} ± {std:F4} ms | per-agent = {perAgent:F4} ms | " +
                  $"{decisionsPerSec:F1} steps/s | measured {_measured} steps, {agentCount} agents");

        WriteCsv(mean, std, perAgent, decisionsPerSec);
    }

    private void WriteCsv(double mean, double std, double perAgent, double stepsPerSec)
    {
        try
        {
            if (!Directory.Exists(csvFolder)) Directory.CreateDirectory(csvFolder);
            string path = Path.Combine(csvFolder, $"inference_time_seed{seed}_{label}.csv");
            var ci = CultureInfo.InvariantCulture;
            bool exists = File.Exists(path);
            using (var w = new StreamWriter(path, append: true))
            {
                if (!exists)
                    w.WriteLine("label,seed,agents,measured_steps,ms_per_step,ms_per_step_std,ms_per_agent,steps_per_sec");
                w.WriteLine(string.Join(",", new string[]
                {
                    label, seed.ToString(ci), agentCount.ToString(ci), _measured.ToString(ci),
                    mean.ToString("F4", ci), std.ToString("F4", ci),
                    perAgent.ToString("F4", ci), stepsPerSec.ToString("F2", ci)
                }));
            }
            Debug.Log($"[InferenceTimeProfiler] wrote {path}");
        }
        catch (System.Exception e) { Debug.LogWarning($"[InferenceTimeProfiler] write failed: {e.Message}"); }
    }
}
