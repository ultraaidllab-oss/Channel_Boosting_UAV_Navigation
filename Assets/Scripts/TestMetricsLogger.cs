using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;
using Unity.MLAgents;

/// <summary>
/// TEST-TIME metrics CSV logger. Drop this on ONE GameObject in the scene (e.g. the
/// SwarmManager object). It writes ONE ROW PER EPISODE containing the swarm-aggregated
/// collision, path-length and efficiency metrics — the numbers you report in a paper.
///
/// WHY A SEPARATE LOGGER (not the training StatsRecorder):
///   - Training scalars are averaged over a CHANGING, still-exploring policy. This logs
///     the FROZEN policy's behaviour, per episode, so you can average offline with variance.
///   - Gated to INFERENCE ONLY (Academy.IsCommunicatorOn == false) so it never fires
///     during training. During training the Python trainer owns logging; this stays silent.
///
/// WHAT IT LOGS (aggregated across all PIEAS_UAV_LEARNER agents, per episode):
///   episode, agents,
///   interAgent_total_mean, interAgent_transit_mean, interAgent_holding_mean,   (per-agent means)
///   interAgent_total_sum,  interAgent_transit_sum,  interAgent_holding_sum,    (swarm totals)
///   transit_rate_per_step,                                                     (SAFETY metric)
///   pathLength_mean,                                                           (avg path length)
///   pathEfficiency_mean,                                                       (0..1, direct-ness)
///   coverage, successRate, loadBalance,                                        (task metrics)
///   episodeSteps, seed, label
///
/// The transit rate is your headline SAFETY number; pathLength_mean is your AVERAGE PATH
/// LENGTH; pathEfficiency_mean is direct-ness. Average these rows offline across episodes
/// (and across seeds) for the final reported mean +/- std.
///
/// USAGE: set 'label' to match the run ("fixed" or "faded"), point 'csvFolder' at your
/// results dir, run the built scene in inference. One CSV per (seed,label); rows accrue
/// as episodes complete. Turn the training-time SwarmVisualLegend CSV OFF for these runs.
/// </summary>
public class TestMetricsLogger : MonoBehaviour
{
    [Header("Output")]
    [Tooltip("Set to 'fixed' or 'faded' (or the run name) so files don't collide.")]
    [SerializeField] private string label = "fixed";
    [SerializeField] private string csvFolder = @"C:\Users\aaa\Desktop\main_11\test_results";

    [Header("Gating")]
    [Tooltip("If true, only log when NOT connected to the Python trainer (i.e. inference/test).")]
    [SerializeField] private bool inferenceOnly = true;
    [Tooltip("Ignore episodes shorter than this many swarm steps (spawn/reset artefacts).")]
    [SerializeField] private int minEpisodeSteps = 50;

    private SwarmManager _swarm;
    private string _csvPath;
    private bool _headerWritten = false;
    private int _episodeIndex = 0;
    private int _prevSwarmStep = 0;
    private int _seed = 0;

    // --- Last-good snapshot, refreshed every frame WHILE the episode runs, so the
    //     values are captured BEFORE OnEpisodeBegin zeroes the agent counters. ---
    private bool  _haveSnapshot = false;
    private int   _snapN, _snapTotalSum, _snapTransitSum, _snapHoldingSum, _snapSteps;
    private float _snapPathLenMean, _snapEffMean;
    private float _snapCoverage, _snapSuccess, _snapLoad;
    private int   _snapFatal, _snapEndReason;

    void Start()
    {
        _swarm = FindObjectOfType<SwarmManager>();
        if (_swarm == null)
            Debug.LogWarning("[TestMetricsLogger] No SwarmManager found; logger will stay idle.");

        var cityGen = FindObjectOfType<CityGenerator>();
        if (cityGen != null) _seed = cityGen.seed;
    }

    void LateUpdate()
    {
        if (_swarm == null) return;

        // Gate: skip entirely during training (communicator on).
        if (inferenceOnly && Academy.IsInitialized && Academy.Instance.IsCommunicatorOn)
            return;

        int step = _swarm.swarmStepCounter;

        // Episode boundary: counter was high, now reset toward 0. Write the LAST snapshot
        // taken while the episode was still running (agent counters not yet zeroed).
        if (step < _prevSwarmStep && _prevSwarmStep >= minEpisodeSteps && _haveSnapshot)
        {
            WriteSnapshotRow();
            _haveSnapshot = false;
        }
        else
        {
            // Mid-episode: refresh the snapshot so we always hold the latest in-episode values.
            RefreshSnapshot(step);
        }

        _prevSwarmStep = step;
    }

    private void RefreshSnapshot(int currentStep)
    {
        if (_swarm.allUAVs == null || _swarm.allUAVs.Count == 0) return;

        var learners = new List<PIEAS_UAV_LEARNER>();
        foreach (var uav in _swarm.allUAVs)
        {
            if (uav == null) continue;
            var l = uav as PIEAS_UAV_LEARNER ?? uav.GetComponent<PIEAS_UAV_LEARNER>();
            if (l != null) learners.Add(l);
        }
        if (learners.Count == 0) return;

        _snapN          = learners.Count;
        _snapTotalSum   = learners.Sum(l => l.InterAgentCollisions);
        _snapTransitSum = learners.Sum(l => l.InterAgentCollisionsTransit);
        _snapHoldingSum = learners.Sum(l => l.InterAgentCollisionsHolding);
        _snapPathLenMean = learners.Average(l => l.PathLengthEpisode);

        var validEff = learners.Select(l => l.PathEfficiency).Where(e => e >= 0f).ToList();
        _snapEffMean = validEff.Count > 0 ? validEff.Average() : -1f;

        _snapCoverage = _swarm.LastTargetCoverage;
        _snapSuccess  = _swarm.LastSuccessRate;
        _snapLoad     = _swarm.LastLoadBalance;
        _snapFatal    = _swarm.FatalCollisionsThisEpisode;
        _snapEndReason= _swarm.LastEpisodeEndReasonCode;
        _snapSteps    = currentStep;
        _haveSnapshot = true;
    }

    private void WriteSnapshotRow()
    {
        int n = Mathf.Max(1, _snapN);
        float totalMean   = (float)_snapTotalSum   / n;
        float transitMean = (float)_snapTransitSum / n;
        float holdingMean = (float)_snapHoldingSum / n;

        // Transit rate per step = the SAFETY metric, normalized by episode length.
        float denomSteps = Mathf.Max(1, _snapSteps);
        float transitRatePerStep = transitMean / denomSteps;

        float pathLenMean = _snapPathLenMean;
        float effMean     = _snapEffMean;
        int   totalSum    = _snapTotalSum;
        int   transitSum  = _snapTransitSum;
        int   holdingSum  = _snapHoldingSum;
        int   episodeSteps = _snapSteps;

        EnsureFileAndHeader();

        var ci = CultureInfo.InvariantCulture;
        string row = string.Join(",", new string[]
        {
            _episodeIndex.ToString(ci),
            n.ToString(ci),
            totalMean.ToString("F4", ci),
            transitMean.ToString("F4", ci),
            holdingMean.ToString("F4", ci),
            totalSum.ToString(ci),
            transitSum.ToString(ci),
            holdingSum.ToString(ci),
            transitRatePerStep.ToString("F6", ci),
            pathLenMean.ToString("F4", ci),
            effMean.ToString("F4", ci),
            _snapCoverage.ToString("F4", ci),
            _snapSuccess.ToString("F4", ci),
            _snapLoad.ToString("F4", ci),
            _snapFatal.ToString(ci),
            _snapEndReason.ToString(ci),
            episodeSteps.ToString(ci),
            _seed.ToString(ci),
            label
        }) + "\n";

        try { File.AppendAllText(_csvPath, row); }
        catch (System.Exception e) { Debug.LogWarning($"[TestMetricsLogger] write failed: {e.Message}"); }

        _episodeIndex++;
    }

    private void EnsureFileAndHeader()
    {
        if (string.IsNullOrEmpty(_csvPath))
        {
            if (!Directory.Exists(csvFolder)) Directory.CreateDirectory(csvFolder);
            _csvPath = Path.Combine(csvFolder, $"test_metrics_seed{_seed}_{label}.csv");
            Debug.Log($"[TestMetricsLogger] Logging test metrics to: {_csvPath}");
        }
        if (!_headerWritten)
        {
            const string header =
                "episode,agents," +
                "interAgent_total_mean,interAgent_transit_mean,interAgent_holding_mean," +
                "interAgent_total_sum,interAgent_transit_sum,interAgent_holding_sum," +
                "transit_rate_per_step,pathLength_mean,pathEfficiency_mean," +
                "coverage,successRate,loadBalance,fatalCollisions,endReason,episodeSteps,seed,label\n";
            File.AppendAllText(_csvPath, header);
            _headerWritten = true;
        }
    }
}
