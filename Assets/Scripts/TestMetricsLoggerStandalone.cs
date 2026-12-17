using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEngine;
using Unity.MLAgents;

/// <summary>
/// SELF-CONTAINED test-time metrics logger (v5.8 — velocity alignment, min inter-UAV distance, held coverage, assignment gap, guidance weight in use; v5.7 — sustained success criterion, agents-held fraction, minSnapshots 1; v5.6 — episode end reason logged; v5.5 obstacle (building) collisions; v5.4 inter-UAV collisions per physics step; v5.3 distance to lr.CurrentTarget)
///
/// - Detects real episode end via SwarmManager.LastEpisodeStats
/// - Coordination / success / collision metrics computed from geometry each snapshot
/// - Per-agent counters (path length, efficiency, collisions) are SNAPSHOTTED each frame and
///   the LAST in-episode value is written, so they are NOT read after the episode reset.
/// - Works in pure inference (communicator off).
/// </summary>
public class TestMetricsLoggerStandalone : MonoBehaviour
{
    [Header("Output")]
    [SerializeField] private string label = "full";
    [SerializeField] private string csvFolder = @"C:\Users\Sahar Shah\Desktop\main_11\test_results";
    [SerializeField] private int seed = 0;

    [Header("Metric definitions")]
    [SerializeField] private float targetCoverageRadius = 8f;
    [Tooltip("Success radius. If 0, read from SwarmManager.GetAgentSuccessRadius().")]
    [SerializeField] private float successRadius = 0f;
    [SerializeField] private int holdSnapshotsRequired = 5;
    [SerializeField] private float closeApproachRadius = 2.0f;
    [Tooltip("Inter-UAV collision: two UAV centres closer than this (match the learner's Hard Collision Radius).")]
    [SerializeField] private float interCollisionRadius = 1.0f;
    [Tooltip("Layer name of buildings/obstacles (the learner uses layer 'obstacle').")]
    [SerializeField] private string obstacleLayerName = "obstacle";
    [Tooltip("Extra distance added to the UAV collider size when testing for obstacle contact (m).")]
    [SerializeField] private float obstacleContactMargin = 0.05f;
    [SerializeField] private string[] targetNames = { "Target1", "Target2", "Target3", "Target4" };

    [Header("Sustained success criterion (v5.7)")]
    [Tooltip("Fraction of targets that must each have at least one UAV within the success radius.")]
    [SerializeField] private float successCoverageRequired = 1.0f;
    [Tooltip("Fraction of UAVs that must be within the success radius of their current target.")]
    [SerializeField] private float successAgentFractionRequired = 0.5f;
    [Tooltip("Both conditions must hold for this many consecutive snapshots (10 x 0.1 s = 1 s).")]
    [SerializeField] private int successSustainSnapshots = 10;

    [Header("Sampling")]
    [SerializeField] private float sampleIntervalSeconds = 0.1f;
    [Tooltip("Episodes with fewer snapshots are not written. Keep low (1) so short episodes are not dropped; 'snapshots' is written per row for later filtering.")]
    [SerializeField] private int minSnapshots = 1;

    [Header("Run settings")]
    [SerializeField] private float testTimeScale = 5f;
    [SerializeField] private bool silenceDebugLogs = true;
    [SerializeField] private bool inferenceOnly = true;

    private SwarmManager _sm;
    private VoronoiTargetAssignment _voro;
    private string _csvPath;
    private bool _headerWritten = false;
    private int _episodeIndex = 0;
    private float _nextSample = 0f;

    private int _snapCount = 0;
    private float _sumCoverage, _sumAtTargetRate, _sumLoadBalance, _sumMeanDist;
    private float _sumVoronoi, _sumHoldRate, _sumCoveredCount;
    private int _closeApproachEvents = 0;

    // LAST in-episode per-agent counters (captured each snapshot, written at boundary) -- FIX
    private float _lastPathLenMean = 0f;
    private float _lastEffMean = -1f;
    private int _lastCollTotal = 0, _lastCollTransit = 0, _lastCollHolding = 0;

    private Transform[] _targets;
    private Dictionary<int, int> _consecInRadius = new Dictionary<int, int>();
    // independent path tracking (position deltas, not agent counter)
    private Dictionary<int, Vector3> _lastPos = new Dictionary<int, Vector3>();
    private Dictionary<int, float> _pathLen = new Dictionary<int, float>();
    private Dictionary<int, Vector3> _startPos = new Dictionary<int, Vector3>();
    private HashSet<int> _agentsEverHeld = new HashSet<int>();
    private int _agentCountForEpisode = 16;

    private float _peakSimSuccess = 0f;
    // v5.7: sustained success tracking
    private int _consecSuccessSnaps = 0, _maxConsecSuccessSnaps = 0;
    private bool _sustainedSuccessHit = false;
    private float _episodeStartTime = 0f, _timeToSustainedSuccess = -1f;
    // v5.8 additional metrics
    private float _sumVelAlign = 0f; private int _velAlignSnaps = 0;
    private float _sumHeldCoverage = 0f;
    private float _sumAssignGap = 0f; private int _assignGapSnaps = 0;
    private float _minInterDist = float.PositiveInfinity;
    private float _lastSnapTime = -1f;
    private static readonly FieldInfo _wField =
        typeof(PIEAS_UAV_LEARNER).GetField("voronoiGuidanceWeight", BindingFlags.NonPublic | BindingFlags.Instance);
    private float _sumSimSuccess = 0f;
    private bool _collectiveSuccessHit = false;

    private int _lastKnownSteps = -1;
    private float _lastKnownReward = float.MinValue;
    private bool _firstDetection = true;

    // ---- v5.4: independent inter-UAV collision counting (every physics step, whole swarm episode) ----
    private PIEAS_UAV_LEARNER[] _cachedLearners = new PIEAS_UAV_LEARNER[0];
    private readonly HashSet<long> _pairsInContact = new HashSet<long>();
    private int _interCollTotal = 0, _interCollTransit = 0, _interCollHolding = 0;

    // ---- v5.5: obstacle (building) collisions, counted per UAV on first contact ----
    private int _obstacleMask = 0;
    private readonly Dictionary<int, float> _uavRadius = new Dictionary<int, float>();
    private readonly HashSet<int> _uavsInObstacleContact = new HashSet<int>();
    private int _obstColl = 0, _lastObstColl = 0;

    void Start()
    {
        Time.timeScale = testTimeScale;
        if (silenceDebugLogs) Debug.unityLogger.logEnabled = false;

        _sm = FindObjectOfType<SwarmManager>();
        if (_sm != null) _voro = _sm.voronoiSystem;
        if (_voro == null) _voro = FindObjectOfType<VoronoiTargetAssignment>();

        if (successRadius <= 0f && _sm != null)
        {
            try { successRadius = _sm.GetAgentSuccessRadius(); } catch { successRadius = 5f; }
        }
        if (successRadius <= 0f) successRadius = 5f;

        CacheTargets();

        int layer = LayerMask.NameToLayer(obstacleLayerName);
        _obstacleMask = layer >= 0 ? (1 << layer) : (1 << 8);   // fallback: layer 8 (PIEAS_UAV.ObstacleMask)
    }

    void CacheTargets()
    {
        var allT = GameObject.FindObjectsOfType<Transform>();
        _targets = targetNames.Select(n => allT.FirstOrDefault(t => t.name == n)).Where(t => t != null).ToArray();
    }

    void Update()
    {
        if (inferenceOnly && Academy.IsInitialized && Academy.Instance.IsCommunicatorOn) return;
        if (Time.time < _nextSample) return;
        _nextSample = Time.time + sampleIntervalSeconds;

        if (_targets == null || _targets.Length == 0) { CacheTargets(); if (_targets.Length == 0) return; }
        var learners = GameObject.FindObjectsOfType<PIEAS_UAV_LEARNER>();
        if (learners.Length == 0) return;
        _cachedLearners = learners;

        AccumulateSnapshot(learners);

        if (_sm != null && _sm.LastEpisodeStats != null)
        {
            int currentSteps = _sm.LastEpisodeStats.steps;
            float currentReward = _sm.LastEpisodeStats.avgReward;
            bool changed = currentSteps != _lastKnownSteps || !Mathf.Approximately(currentReward, _lastKnownReward);

            if (changed)
            {
                if (!_firstDetection && _snapCount >= minSnapshots) WriteEpisodeRow();
                _firstDetection = false;
                ResetEpisodeAccumulators();
                _lastKnownSteps = currentSteps;
                _lastKnownReward = currentReward;
            }
        }
    }

    // v5.4: count a collision each time a UAV pair comes closer than interCollisionRadius
    // (rising edge, so a sustained contact counts once). Runs every physics step, so fast
    // pass-throughs are not missed, and it is independent of per-agent episode resets.
    void FixedUpdate()
    {
        if (inferenceOnly && Academy.IsInitialized && Academy.Instance.IsCommunicatorOn) return;
        var L = _cachedLearners;
        if (L == null || L.Length < 2) return;
        for (int i = 0; i < L.Length; i++)
        {
            if (L[i] == null) continue;
            Transform a = (L[i].UAV != null) ? L[i].UAV : L[i].transform;
            int ida = L[i].GetInstanceID();
            for (int j = i + 1; j < L.Length; j++)
            {
                if (L[j] == null) continue;
                Transform b = (L[j].UAV != null) ? L[j].UAV : L[j].transform;
                int idb = L[j].GetInstanceID();
                long key = ida < idb ? (((long)ida) << 32) ^ (uint)idb : (((long)idb) << 32) ^ (uint)ida;
                float pairDist = Vector3.Distance(a.position, b.position);
                if (pairDist < _minInterDist) _minInterDist = pairDist;   // v5.8
                bool touching = pairDist < interCollisionRadius;
                if (touching)
                {
                    if (_pairsInContact.Add(key))   // new contact
                    {
                        _interCollTotal++;
                        if (IsHolding(L[i], a) || IsHolding(L[j], b)) _interCollHolding++;
                        else _interCollTransit++;
                    }
                }
                else _pairsInContact.Remove(key);
            }
        }
        CountObstacleContacts(L);
    }

    // v5.5: a UAV is in obstacle contact when its collider (plus a small margin) overlaps an
    // obstacle-layer collider. Each new contact counts once; it must separate before counting again.
    private void CountObstacleContacts(PIEAS_UAV_LEARNER[] L)
    {
        for (int i = 0; i < L.Length; i++)
        {
            if (L[i] == null) continue;
            Transform t = (L[i].UAV != null) ? L[i].UAV : L[i].transform;
            int id = L[i].GetInstanceID();
            if (!_uavRadius.TryGetValue(id, out float r))
            {
                var col = t.GetComponentInChildren<Collider>();
                r = col != null ? Mathf.Max(col.bounds.extents.x, col.bounds.extents.y, col.bounds.extents.z) : 0.5f;
                _uavRadius[id] = r;
            }
            bool contact = Physics.CheckSphere(t.position, r + obstacleContactMargin, _obstacleMask,
                                               QueryTriggerInteraction.Ignore);
            if (contact) { if (_uavsInObstacleContact.Add(id)) _obstColl++; }
            else _uavsInObstacleContact.Remove(id);
        }
    }

    private bool IsHolding(PIEAS_UAV_LEARNER lr, Transform tr)
    {
        Transform tgt = lr.CurrentTarget;
        return tgt != null && Vector3.Distance(tr.position, tgt.position) <= successRadius;
    }

    private void AccumulateSnapshot(PIEAS_UAV_LEARNER[] learners)
    {
        _agentCountForEpisode = learners.Length;
        int nTargets = _targets.Length;
        int[] agentsPerTarget = new int[nTargets];
        int agentsAtTarget = 0, agentsHoldingNow = 0, alignedCount = 0;
        float sumDist = 0f; int distCount = 0;
        float dtSnap = (_lastSnapTime >= 0f) ? Time.time - _lastSnapTime : 0f;   // v5.8
        float velAlignSum = 0f; int velAlignN = 0;
        float gapSum = 0f; int gapN = 0;

        foreach (var lr in learners)
        {
            Transform tr = (lr.UAV != null) ? lr.UAV : lr.transform;
            int id = lr.GetInstanceID();
            int ti = lr.CurrentTargetIndex;

            // independent path length: sum distance moved between snapshots
            Vector3 pos = tr.position;
            // v5.8: velocity from position change since the last snapshot; alignment with
            // the direction to the target the agent is actually pursuing (lr.CurrentTarget)
            if (dtSnap > 1e-4f && _lastPos.TryGetValue(id, out var prevForVel) && lr.CurrentTarget != null)
            {
                Vector3 vel = (pos - prevForVel) / dtSnap;
                Vector3 toT = lr.CurrentTarget.position - pos;
                if (vel.magnitude > 0.1f && toT.magnitude > 0.01f)
                {
                    velAlignSum += Vector3.Dot(vel.normalized, toT.normalized);
                    velAlignN++;
                }
            }
            // v5.8: assignment gap = distance to pursued target minus distance to nearest target
            if (lr.CurrentTarget != null)
            {
                float nearest = float.PositiveInfinity;
                foreach (var t in _targets)
                    if (t != null) nearest = Mathf.Min(nearest, Vector3.Distance(pos, t.position));
                if (!float.IsPositiveInfinity(nearest))
                {
                    gapSum += Mathf.Max(0f, Vector3.Distance(pos, lr.CurrentTarget.position) - nearest);
                    gapN++;
                }
            }
            if (!_startPos.ContainsKey(id)) _startPos[id] = pos;
            if (_lastPos.TryGetValue(id, out var prev))
                _pathLen[id] = (_pathLen.TryGetValue(id, out var pl) ? pl : 0f) + Vector3.Distance(prev, pos);
            _lastPos[id] = pos;

            // FIX v5.3: measure distance to the target the agent is actually pursuing
            // (lr.CurrentTarget). Looking it up by index in targetNames was wrong because
            // SwarmManager's target order differs from Target1..Target4 (index 0 = Target3).
            Transform tgt = lr.CurrentTarget;
            if (ti >= 0 && ti < nTargets && tgt != null)
            {
                agentsPerTarget[ti]++;
                float d = Vector3.Distance(tr.position, tgt.position);
                sumDist += d; distCount++;
                if (d <= targetCoverageRadius) agentsAtTarget++;
                if (d <= successRadius)
                {
                    agentsHoldingNow++;
                    int c = _consecInRadius.TryGetValue(id, out var v) ? v + 1 : 1;
                    _consecInRadius[id] = c;
                    if (c >= holdSnapshotsRequired) _agentsEverHeld.Add(id);
                }
                else _consecInRadius[id] = 0;
            }
            if (_voro != null) { try { if (_voro.GetVoronoiTargetForAgent(lr) == ti) alignedCount++; } catch { } }
        }

        int covered = 0;
        for (int i = 0; i < nTargets; i++)
        {
            if (_targets[i] == null) continue;
            if (learners.Any(lr => Vector3.Distance(((lr.UAV != null) ? lr.UAV : lr.transform).position, _targets[i].position) <= targetCoverageRadius))
                covered++;
        }

        float coverage = nTargets > 0 ? (float)covered / nTargets : 0f;
        float atTargetRate = learners.Length > 0 ? (float)agentsAtTarget / learners.Length : 0f;
        float holdRate = learners.Length > 0 ? (float)agentsHoldingNow / learners.Length : 0f;
        float meanDist = distCount > 0 ? sumDist / distCount : -1f;
        float loadBalance = ComputeLoadBalance(agentsPerTarget, learners.Length);
        float voro = (_voro != null && learners.Length > 0) ? (float)alignedCount / learners.Length : -1f;

        for (int i = 0; i < learners.Length; i++)
        {
            Transform a = (learners[i].UAV != null) ? learners[i].UAV : learners[i].transform;
            for (int j = i + 1; j < learners.Length; j++)
            {
                Transform b = (learners[j].UAV != null) ? learners[j].UAV : learners[j].transform;
                if (Vector3.Distance(a.position, b.position) < closeApproachRadius) _closeApproachEvents++;
            }
        }

        float simSuccess = learners.Length > 0 ? (float)agentsHoldingNow / learners.Length : 0f;
        _sumSimSuccess += simSuccess;
        if (simSuccess > _peakSimSuccess) _peakSimSuccess = simSuccess;
        // original (lenient) criterion, kept for comparison: single snapshot, coverage radius
        if (coverage >= 0.50f && simSuccess >= 0.20f) _collectiveSuccessHit = true;

        // v5.7: sustained criterion. Targets count as held only if a UAV is within the
        // SUCCESS radius (not the coverage radius); both conditions must persist for
        // successSustainSnapshots consecutive snapshots.
        int heldTargets = 0;
        for (int i = 0; i < nTargets; i++)
        {
            if (_targets[i] == null) continue;
            if (learners.Any(lr => Vector3.Distance(((lr.UAV != null) ? lr.UAV : lr.transform).position, _targets[i].position) <= successRadius))
                heldTargets++;
        }
        float heldCoverage = nTargets > 0 ? (float)heldTargets / nTargets : 0f;
        _sumHeldCoverage += heldCoverage;                                        // v5.8
        if (velAlignN > 0) { _sumVelAlign += velAlignSum / velAlignN; _velAlignSnaps++; }
        if (gapN > 0) { _sumAssignGap += gapSum / gapN; _assignGapSnaps++; }
        _lastSnapTime = Time.time;
        bool successNow = heldCoverage >= successCoverageRequired - 1e-4f &&
                          simSuccess >= successAgentFractionRequired - 1e-4f;
        _consecSuccessSnaps = successNow ? _consecSuccessSnaps + 1 : 0;
        if (_consecSuccessSnaps > _maxConsecSuccessSnaps) _maxConsecSuccessSnaps = _consecSuccessSnaps;
        if (!_sustainedSuccessHit && _consecSuccessSnaps >= successSustainSnapshots)
        {
            _sustainedSuccessHit = true;
            _timeToSustainedSuccess = Time.time - _episodeStartTime;
        }

        // ---- Independent path length + efficiency (position-based, not agent counter) ----
        if (_pathLen.Count > 0)
        {
            _lastPathLenMean = (float)_pathLen.Values.Average();
            // efficiency = straight-line displacement / path travelled, averaged over agents
            float effSum = 0f; int effN = 0;
            foreach (var kv in _pathLen)
            {
                int id = kv.Key; float travelled = kv.Value;
                if (travelled > 0.01f && _startPos.ContainsKey(id) && _lastPos.ContainsKey(id))
                {
                    float straight = Vector3.Distance(_startPos[id], _lastPos[id]);
                    effSum += Mathf.Clamp01(straight / travelled); effN++;
                }
            }
            _lastEffMean = effN > 0 ? effSum / effN : -1f;
        }
        // v5.4: collisions from the independent per-physics-step counter (whole swarm episode)
        _lastCollTotal   = _interCollTotal;
        _lastCollTransit = _interCollTransit;
        _lastCollHolding = _interCollHolding;
        _lastObstColl    = _obstColl;

        _sumCoverage += coverage; _sumAtTargetRate += atTargetRate; _sumLoadBalance += loadBalance;
        _sumHoldRate += holdRate; _sumCoveredCount += covered;
        if (meanDist >= 0f) _sumMeanDist += meanDist;
        if (voro >= 0f) _sumVoronoi += voro;
        _snapCount++;
    }

    private float ComputeLoadBalance(int[] agentsPerTarget, int totalAgents)
    {
        int k = agentsPerTarget.Length;
        if (k == 0 || totalAgents == 0) return 0f;
        float ideal = (float)totalAgents / k, totalDev = 0f;
        for (int i = 0; i < k; i++) totalDev += Mathf.Abs(agentsPerTarget[i] - ideal);
        return ideal > 0f ? Mathf.Clamp01(1f - (totalDev / k) / ideal) : 1f;
    }

    private void WriteEpisodeRow()
    {
        float reward = -999f; int epLen = -1; float successSm = -1f, holdCounterSm = -1f;
        int endReason = -1;   // 0=CollectiveSuccess 1=Timeout 2=AllAgentsFailed 3=NearSuccess 4=ManualReset 5=FatalCollision
        if (_sm != null)
        {
            try { if (_sm.LastEpisodeStats != null) { reward = _sm.LastEpisodeStats.avgReward; epLen = _sm.LastEpisodeStats.steps; successSm = _sm.LastEpisodeStats.successRate; } } catch { }
            try { holdCounterSm = _sm.GetSwarmHoldCounter(); } catch { }
            try { endReason = _sm.LastEpisodeEndReasonCode; } catch { }
        }

        float peakSuccess = _peakSimSuccess;
        float meanSuccess = _snapCount > 0 ? _sumSimSuccess / _snapCount : 0f;
        float holdRateAvg = _snapCount > 0 ? _sumHoldRate / _snapCount : 0f;

        // use LAST in-episode captured per-agent counters (FIX)
        int cTotal = _lastCollTotal, cTransit = _lastCollTransit, cHolding = _lastCollHolding;
        float pathLenMean = _lastPathLenMean;
        float effMean = _lastEffMean;

        float avgCoverage = _snapCount > 0 ? _sumCoverage / _snapCount : 0f;
        float avgAtTarget = _snapCount > 0 ? _sumAtTargetRate / _snapCount : 0f;
        float avgLoad = _snapCount > 0 ? _sumLoadBalance / _snapCount : 0f;
        float avgMeanDist = _snapCount > 0 ? _sumMeanDist / _snapCount : -1f;
        float avgVoro = (_voro != null && _snapCount > 0) ? _sumVoronoi / _snapCount : -1f;
        float avgCoveredCount = _snapCount > 0 ? _sumCoveredCount / _snapCount : 0f;
        float cActualRate = _snapCount > 0 ? (float)cTotal / _snapCount : 0f;
        float cTransitRate = _snapCount > 0 ? (float)cTransit / _snapCount : 0f;
        float closeApproachRate = _snapCount > 0 ? (float)_closeApproachEvents / _snapCount : 0f;
        float episodeSuccess = _collectiveSuccessHit ? 1f : 0f;

        EnsureFileAndHeader();
        var ci = CultureInfo.InvariantCulture;
        string row = string.Join(",", new string[]
        {
            _episodeIndex.ToString(ci), _agentCountForEpisode.ToString(ci),
            reward.ToString("F4", ci), epLen.ToString(ci), endReason.ToString(ci),
            avgCoverage.ToString("F4", ci), avgAtTarget.ToString("F4", ci),
            avgLoad.ToString("F4", ci), avgMeanDist.ToString("F4", ci), avgCoveredCount.ToString("F4", ci),
            avgVoro.ToString("F4", ci),
            episodeSuccess.ToString("F4", ci), peakSuccess.ToString("F4", ci), meanSuccess.ToString("F4", ci), holdRateAvg.ToString("F4", ci),
            successSm.ToString("F4", ci), holdCounterSm.ToString("F4", ci),
            cTotal.ToString(ci), cTransit.ToString(ci), cHolding.ToString(ci),
            cActualRate.ToString("F6", ci), cTransitRate.ToString("F6", ci),
            _closeApproachEvents.ToString(ci), closeApproachRate.ToString("F6", ci),
            _lastObstColl.ToString(ci), (_snapCount > 0 ? (float)_lastObstColl / _snapCount : 0f).ToString("F6", ci),
            pathLenMean.ToString("F4", ci), effMean.ToString("F4", ci),
            _snapCount.ToString(ci), seed.ToString(ci), label,
            // v5.7 columns
            (_sustainedSuccessHit ? 1f : 0f).ToString("F4", ci),
            _timeToSustainedSuccess.ToString("F4", ci),
            _maxConsecSuccessSnaps.ToString(ci),
            (_agentCountForEpisode > 0 ? (float)_agentsEverHeld.Count / _agentCountForEpisode : 0f).ToString("F4", ci),
            // v5.8 columns
            (_velAlignSnaps > 0 ? _sumVelAlign / _velAlignSnaps : -1f).ToString("F4", ci),
            (float.IsPositiveInfinity(_minInterDist) ? -1f : _minInterDist).ToString("F4", ci),
            (_snapCount > 0 ? _sumHeldCoverage / _snapCount : 0f).ToString("F4", ci),
            (_assignGapSnaps > 0 ? _sumAssignGap / _assignGapSnaps : -1f).ToString("F4", ci),
            GuidanceWeightInUse().ToString("F4", ci),
            EnvParam("voronoi_guidance_weight_t1").ToString("F4", ci),
            EnvParam("emergency_intervention_t1").ToString("F4", ci),
            EnvParam("hold_tolerance_radius").ToString("F4", ci)
        }) + "\n";
        try { File.AppendAllText(_csvPath, row); } catch { }
        _episodeIndex++;
    }

    // v5.8: mean guidance weight actually set on the learners (read from their private field)
    private float GuidanceWeightInUse()
    {
        if (_wField == null || _cachedLearners == null || _cachedLearners.Length == 0) return -1f;
        float sum = 0f; int n = 0;
        foreach (var lr in _cachedLearners)
        {
            if (lr == null) continue;
            try { sum += (float)_wField.GetValue(lr); n++; } catch { }
        }
        return n > 0 ? sum / n : -1f;
    }

    // v5.8: value supplied by the trainer YAML; -1 means "not supplied" (code default is used)
    private float EnvParam(string name)
    {
        try { return Academy.IsInitialized ? Academy.Instance.EnvironmentParameters.GetWithDefault(name, -1f) : -1f; }
        catch { return -1f; }
    }

    private void ResetEpisodeAccumulators()
    {
        _snapCount = 0;
        _sumCoverage = _sumAtTargetRate = _sumLoadBalance = _sumMeanDist = 0f;
        _sumVoronoi = _sumHoldRate = _sumCoveredCount = 0f;
        _closeApproachEvents = 0;
        _consecInRadius.Clear(); _agentsEverHeld.Clear();
        _peakSimSuccess = 0f; _sumSimSuccess = 0f; _collectiveSuccessHit = false;
        _consecSuccessSnaps = 0; _maxConsecSuccessSnaps = 0;
        _sustainedSuccessHit = false; _timeToSustainedSuccess = -1f;
        _episodeStartTime = Time.time;
        _sumVelAlign = 0f; _velAlignSnaps = 0; _sumHeldCoverage = 0f;
        _sumAssignGap = 0f; _assignGapSnaps = 0;
        _minInterDist = float.PositiveInfinity; _lastSnapTime = -1f;
        _lastPathLenMean = 0f; _lastEffMean = -1f;
        _lastPos.Clear(); _pathLen.Clear(); _startPos.Clear();
        _lastCollTotal = _lastCollTransit = _lastCollHolding = 0;
        _interCollTotal = _interCollTransit = _interCollHolding = 0;
        _pairsInContact.Clear();
        _obstColl = 0; _lastObstColl = 0;
        _uavsInObstacleContact.Clear();
    }

    private void EnsureFileAndHeader()
    {
        if (string.IsNullOrEmpty(_csvPath))
        {
            if (!Directory.Exists(csvFolder)) Directory.CreateDirectory(csvFolder);
            _csvPath = Path.Combine(csvFolder, $"test_metrics_seed{seed}_{label}.csv");
        }
        if (!_headerWritten)
        {
            const string header =
                "episode,agents,reward,episodeLength,endReason," +
                "coverage,atTargetRate,loadBalance,meanDistToTarget,coveredTargets_count," +
                "coordination_efficiency," +
                "episodeSuccess,peakSuccessRate,meanSuccessRate,holdRate_ind," +
                "successRate_sm,holdCounter_sm," +
                "collisions_actual,collisions_transit,collisions_holding," +
                "collisions_actual_rate,collisions_transit_rate," +
                "closeApproach_count,closeApproach_rate," +
                "obstacleCollisions,obstacleCollisions_rate," +
                "pathLength_mean,pathEfficiency_mean," +
                "snapshots,seed,label," +
                "sustainedSuccess,timeToSustainedSuccess,maxConsecSuccessSnaps,agentsHeldFraction," +
                "velocityAlignment,minInterUavDistance,heldCoverage,assignmentGap," +
                "w_inUse,w_envParam,emergency_envParam,holdTolerance_envParam\n";
            File.AppendAllText(_csvPath, header);
            _headerWritten = true;
        }
    }
}
