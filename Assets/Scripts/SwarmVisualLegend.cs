using UnityEngine;

/// <summary>
/// On-screen legend + runtime toggles. Put this on a single GameObject.
/// Keys 1-6 toggle layers. Key 0 toggles the legend panel itself.
/// </summary>
public class SwarmVisualLegend : MonoBehaviour
{
    [Header("Legend")]
    [SerializeField] private bool showLegend = true;
    [SerializeField] private bool showToggleHints = true;
    [SerializeField] private int fontSize = 13;
    [SerializeField] private Vector2 panelPadding = new Vector2(12, 12);

    [Header("Coverage counter")]
    [SerializeField] private bool showCoverage = true;

    [SerializeField] private float refreshEvery = 0.25f;   // seconds between recounts
    private int _overrideCount;        // agents whose PPO target != Voronoi recommendation
    private float _overridePctSmoothed = -1f;   // EMA of override %, -1 = not yet initialized
    private float _alignPctSmoothed        = -1f;   // NEW
    private float _nearestPctSmoothed       = -1f;   // NEW (services-nearest overall)
    private float _nearestStalePctSmoothed  = -1f;   // NEW (services-nearest on stale subset)
    
    [SerializeField] private float smoothing = 0.1f;   // 0..1, lower = smoother/slower
    private int _agentsConsidered;     // agents that had both a valid PPO and Voronoi target
    private int _alignCount;           // agents whose PPO target == Voronoi recommendation
    private int _servicesNearestCount; // agents servicing their nearest target
    private int _staleCount;           // agents where Voronoi assigned != nearest (H4 subset size)
    private int _servicesNearestStale; // among stale agents, how many service nearest

    [Header("CSV logging (H4 eval)")]
    [SerializeField] private bool logToCsv = true;
    [SerializeField] private string csvLabel = "faded";   // set to "fixed" for the fixed run
    [SerializeField] private string csvFolder = @"C:\Users\aaa\Desktop\main_11\h4_results";
    private string _csvPath;
    private bool _csvHeaderWritten = false;
    private SwarmManager _swarm;
    private float _nextRefresh;
    private int _distinctCovered;      // how many targets have >=1 drone AIMED at them
    private int _totalTargets;
    private int[] _perTargetCount;     // drones aimed at each target index
    private int _distinctReached;      // how many targets have >=1 drone WITHIN success radius
    private int[] _perTargetReached;   // drones physically within radius of each target

    private GUIStyle _label;
    private GUIStyle _header;
    private Texture2D _swatch;   // 1x1 white texture we tint per row
    private Texture2D _bg;       // panel background

    void Awake()
    {
        _swatch = MakeTex(Color.white);
        _bg     = MakeTex(new Color(0f, 0f, 0f, 0.7f));
    }

    void Update()
    {
        // Runtime toggles — no UI wiring needed.
        if (Input.GetKeyDown(KeyCode.Alpha0)) showLegend = !showLegend;
        if (Input.GetKeyDown(KeyCode.Alpha1)) SwarmVisualDebug.ShowHeadingRays  = !SwarmVisualDebug.ShowHeadingRays;
        if (Input.GetKeyDown(KeyCode.Alpha2)) SwarmVisualDebug.ShowAimRays      = !SwarmVisualDebug.ShowAimRays;
        if (Input.GetKeyDown(KeyCode.Alpha3)) SwarmVisualDebug.ShowCommLinks    = !SwarmVisualDebug.ShowCommLinks;
        if (Input.GetKeyDown(KeyCode.Alpha4)) SwarmVisualDebug.ShowAssignments  = !SwarmVisualDebug.ShowAssignments;
        if (Input.GetKeyDown(KeyCode.Alpha5)) SwarmVisualDebug.ShowVoronoi      = !SwarmVisualDebug.ShowVoronoi;
        if (Input.GetKeyDown(KeyCode.Alpha6)) SwarmVisualDebug.ShowTargetMotion = !SwarmVisualDebug.ShowTargetMotion;

        if (showCoverage && Time.unscaledTime >= _nextRefresh)
        {
            _nextRefresh = Time.unscaledTime + Mathf.Max(0.05f, refreshEvery);
            RecountCoverage();
        }
    }

    /// <summary>
    /// Counts how many DISTINCT targets the drones are currently aimed at
    /// (via each UAV's CurrentTarget). If this reads 1 while _totalTargets is 4,
    /// every drone has collapsed onto one target — the "only one target" bug.
    /// </summary>
    private void RecountCoverage()
    {
        if (_swarm == null) _swarm = FindObjectOfType<SwarmManager>();
        if (_swarm == null || _swarm.allTargets == null) { _totalTargets = 0; return; }

        _totalTargets = _swarm.allTargets.Count;
        if (_perTargetCount == null || _perTargetCount.Length != _totalTargets)
        {
            _perTargetCount   = new int[Mathf.Max(0, _totalTargets)];
            _perTargetReached = new int[Mathf.Max(0, _totalTargets)];
        }
        else
        {
            System.Array.Clear(_perTargetCount, 0, _perTargetCount.Length);
            System.Array.Clear(_perTargetReached, 0, _perTargetReached.Length);
        }

        if (_swarm.allUAVs == null) { _distinctCovered = 0; _distinctReached = 0; return; }

        _overrideCount = 0;
        _agentsConsidered = 0;
        _alignCount = 0;
        _servicesNearestCount = 0;
        _staleCount = 0;
        _servicesNearestStale = 0;

        float radius = _swarm.agentSuccessRadius;   // physical "reached" threshold (default 6m)

        foreach (var uav in _swarm.allUAVs)
        {
            if (uav == null) continue;

            // ASSIGNED: what its red ray points at
            if (uav.CurrentTarget != null)
            {
                int idx = _swarm.allTargets.IndexOf(uav.CurrentTarget);
                if (idx >= 0 && idx < _perTargetCount.Length) _perTargetCount[idx]++;
            }

            // REACHED: physically within success radius of ANY target
            for (int t = 0; t < _totalTargets; t++)
            {
                Transform tgt = _swarm.allTargets[t];
                if (tgt == null) continue;
                if (Vector3.Distance(uav.transform.position, tgt.position) <= radius)
                    _perTargetReached[t]++;
            }
            // --- PPO vs Voronoi mismatch (override) ---
            var voro = _swarm.GetComponent<VoronoiTargetAssignment>();
            int ppoIdx  = (uav is PIEAS_UAV_LEARNER lr) ? lr.CurrentTargetIndex : _swarm.GetUAVTarget(uav);
            int voroIdx = voro != null ? voro.GetVoronoiTargetForAgent(uav) : -1;
            // nearest target for this agent (independent of Voronoi / distance-only)
            int nearestIdx = (uav is PIEAS_UAV_LEARNER lr2) ? lr2.ComputeNearestTargetIndex() : -1;

            if (ppoIdx >= 0 && voroIdx >= 0)
            {
                _agentsConsidered++;
                if (ppoIdx != voroIdx) _overrideCount++;   // override (existing)
                else                   _alignCount++;       // alignment (new: they match)

                // H4: is the agent servicing its NEAREST target?
                if (nearestIdx >= 0 && ppoIdx == nearestIdx) _servicesNearestCount++;

                // H4 discriminating subset: Voronoi-assigned != nearest ("stale")
                if (nearestIdx >= 0 && voroIdx != nearestIdx)
                {
                    _staleCount++;
                    if (ppoIdx == nearestIdx) _servicesNearestStale++;
                }
            }

        }

        _distinctCovered = 0;
        _distinctReached = 0;
       

        for (int i = 0; i < _perTargetCount.Length; i++)
        {
            if (_perTargetCount[i]   > 0) _distinctCovered++;
            if (_perTargetReached[i] > 0) _distinctReached++;
        }

         // --- smooth the override % across refreshes (EMA) ---
        if (_agentsConsidered > 0)
        {
            float instOverride = 100f * _overrideCount        / _agentsConsidered;
            float instAlign    = 100f * _alignCount           / _agentsConsidered;
            float instNearest  = 100f * _servicesNearestCount / _agentsConsidered;

            _overridePctSmoothed = (_overridePctSmoothed < 0f) ? instOverride
                                 : Mathf.Lerp(_overridePctSmoothed, instOverride, smoothing);
            _alignPctSmoothed    = (_alignPctSmoothed    < 0f) ? instAlign
                                 : Mathf.Lerp(_alignPctSmoothed, instAlign, smoothing);
            _nearestPctSmoothed  = (_nearestPctSmoothed  < 0f) ? instNearest
                                 : Mathf.Lerp(_nearestPctSmoothed, instNearest, smoothing);
        }
        // stale subset has its own denominator (_staleCount), smooth separately
        if (_staleCount > 0)
        {
            float instNearestStale = 100f * _servicesNearestStale / _staleCount;
            _nearestStalePctSmoothed = (_nearestStalePctSmoothed < 0f) ? instNearestStale
                                     : Mathf.Lerp(_nearestStalePctSmoothed, instNearestStale, smoothing);
        }  
        // --- CSV logging for offline H4 averaging ---
        if (logToCsv && _agentsConsidered > 0)
        {
            if (string.IsNullOrEmpty(_csvPath))
            {
                if (!System.IO.Directory.Exists(csvFolder))
                    System.IO.Directory.CreateDirectory(csvFolder);

                // pull the seed from the city generator so each layout gets its own file
                int seed = 0;
                var cityGen = FindObjectOfType<CityGenerator>();
                if (cityGen != null) seed = cityGen.seed;   // public field, direct access

                _csvPath = System.IO.Path.Combine(csvFolder,
                    $"h4_metrics_seed{seed}_{csvLabel}.csv");

                Debug.Log($"[H4 CSV] Seed {seed}, logging to: {_csvPath}");
            }

            if (!_csvHeaderWritten)
            {
                System.IO.File.AppendAllText(_csvPath,
                    //"time,considered,override,align,servicesNearest,staleCount,servicesNearestStale\n");
                    "time,considered,override,align,servicesNearest,staleCount,servicesNearestStale,coverage,success,loadBalance\n");
                _csvHeaderWritten = true;
                Debug.Log($"[H4 CSV] Logging to: {_csvPath}");
            }

         string row = string.Format("{0:F2},{1},{2},{3},{4},{5},{6},{7:F4},{8:F4},{9:F4}\n",
            Time.unscaledTime, _agentsConsidered, _overrideCount, _alignCount,
            _servicesNearestCount, _staleCount, _servicesNearestStale,
            _swarm.LastTargetCoverage, _swarm.LastSuccessRate, _swarm.LastLoadBalance);

            System.IO.File.AppendAllText(_csvPath, row);
        }            
    }

    void OnGUI()
    {
        if (!showLegend) return;
        EnsureStyles();

        // ---- rows: (color, meaning, layer-flag, hotkey) ----
        (Color c, string text, bool on, string key)[] rows =
        {
            (Color.blue,                 "Blue ray  = UAV heading (forward)",       SwarmVisualDebug.ShowHeadingRays,  "1"),
            (Color.red,                  "Red ray   = UAV -> assigned target",      SwarmVisualDebug.ShowAimRays,      "2"),
            (Color.gray,                 "Gray ray  = UAV has NO target",           SwarmVisualDebug.ShowAimRays,      "2"),
            (Color.green,                "Green line= UAVs in comm range",          SwarmVisualDebug.ShowCommLinks,    "3"),
            (Color.red,                  "Red line  = UAVs too close (collision)",  SwarmVisualDebug.ShowCommLinks,    "3"),
            (Color.white,                "Wire sphere r5 = a TARGET",               SwarmVisualDebug.ShowAssignments,  "4"),
            (Color.white,                "Solid sphere r0.5 = UAV assignment",      SwarmVisualDebug.ShowAssignments,  "4"),
            (Color.green,                "Green sphere r2 = Voronoi cell center",   SwarmVisualDebug.ShowVoronoi,      "5"),
            (Color.yellow,               "Yellow = moving-target destination",      SwarmVisualDebug.ShowTargetMotion, "6"),
            (Color.cyan,                 "Cyan ray = target velocity",              SwarmVisualDebug.ShowTargetMotion, "6"),
            (Color.magenta,              "Magenta = target waypoints (in Play!)",   SwarmVisualDebug.ShowTargetMotion, "6"),
        };

        float lineH   = fontSize + 8f;
        float swatchW = fontSize + 4f;
        float width   = 430f;
        int   extraRows = showCoverage ? 8 : 0;   // 2 headlines + 2 breakdowns + spacer
        float height  = panelPadding.y * 2 + lineH * (rows.Length + 2 + extraRows);

        Rect panel = new Rect(5, 10, width, height);
        GUI.DrawTexture(panel, _bg);

        float x = panel.x + panelPadding.x;
        float y = panel.y + panelPadding.y;

        GUI.Label(new Rect(x, y, width, lineH), "SWARM VISUAL LEGEND", _header);
        y += lineH;

        foreach (var r in rows)
        {
            // color swatch
            Color prev = GUI.color;
            GUI.color = r.c;
            GUI.DrawTexture(new Rect(x, y + 2, swatchW, fontSize), _swatch);
            GUI.color = prev;

            // dim the text when its layer is off
            _label.normal.textColor = r.on ? Color.white : new Color(1f, 1f, 1f, 0.35f);

            string suffix = showToggleHints ? $"   [{(r.on ? "on" : "off")}·{r.key}]" : "";
            GUI.Label(new Rect(x + swatchW + 8, y, width - swatchW - 20, lineH), r.text + suffix, _label);
            y += lineH;
        }

        // ---- coverage counter ----
        if (showCoverage)
        {
            y += 4f;

            // ASSIGNED (by CurrentTarget / red ray)
            bool spreadOK = _totalTargets > 0 && _distinctCovered == _totalTargets;
            _label.normal.textColor = _totalTargets == 0
                ? new Color(1f, 1f, 1f, 0.5f)
                : (spreadOK ? Color.green : new Color(1f, 0.55f, 0.1f));
            string assignedLine = _totalTargets == 0
                ? "Assigned: (no SwarmManager found)"
                : $"Assigned: {_distinctCovered}/{_totalTargets}" +
                  (spreadOK ? "  ✓ spread OK" : "  ← drones bunched!");
            GUI.Label(new Rect(x, y, width, lineH), assignedLine, _label);
            y += lineH;
            y = DrawBreakdown(_perTargetCount, x, y, swatchW, lineH);

            // REACHED (physical distance <= agentSuccessRadius)
            if (_totalTargets > 0)
            {
                bool allReached = _distinctReached == _totalTargets;
                _label.normal.textColor = allReached ? Color.green : new Color(1f, 0.55f, 0.1f);
                GUI.Label(new Rect(x, y, width, lineH),
                    $"Reached:  {_distinctReached}/{_totalTargets}" +
                    (allReached ? "  ✓ all serviced" : "  (within success radius)"), _label);
                y += lineH;
                y = DrawBreakdown(_perTargetReached, x, y, swatchW, lineH);
            }
            // PPO vs Voronoi override line
            if (_overridePctSmoothed >= 0f)
            {
                _label.normal.textColor = _overridePctSmoothed < 1f ? Color.green : new Color(1f, 0.55f, 0.1f);
                GUI.Label(new Rect(x, y, width, lineH),
                    $"PPO override: {_overridePctSmoothed:F0}%  (now {_overrideCount}/{_agentsConsidered})", _label);
                y += lineH;
            }

            // --- Alignment (smoothed; complements override) ---
            if (_alignPctSmoothed >= 0f)
            {
                _label.normal.textColor = Color.white;
                GUI.Label(new Rect(x, y, width, lineH),
                    $"Alignment: {_alignPctSmoothed:F0}%  (now {_alignCount}/{_agentsConsidered})", _label);
                y += lineH;
            }

            // --- Services-nearest overall (smoothed, H4) ---
            if (_nearestPctSmoothed >= 0f)
            {
                _label.normal.textColor = Color.white;
                GUI.Label(new Rect(x, y, width, lineH),
                    $"Services nearest: {_nearestPctSmoothed:F0}%  (now {_servicesNearestCount}/{_agentsConsidered})", _label);
                y += lineH;
            }

            // --- Services-nearest on STALE subset (smoothed, decisive H4) ---
            if (_nearestStalePctSmoothed >= 0f)
            {
                _label.normal.textColor = new Color(0.4f, 0.9f, 1f);   // cyan to stand out
                GUI.Label(new Rect(x, y, width, lineH),
                    $"  ...on stale subset: {_nearestStalePctSmoothed:F0}%  (now {_servicesNearestStale}/{_staleCount})", _label);
                y += lineH;
            }

        }






        _label.normal.textColor = new Color(1f, 1f, 1f, 0.6f);
        GUI.Label(new Rect(x, y, width, lineH), "Keys 1-6 toggle layers · 0 hides this panel", _label);
    }

    /// <summary>Draws one row of colored swatches + per-target counts. Returns new y.</summary>
    private float DrawBreakdown(int[] counts, float x, float y, float swatchW, float lineH)
    {
        if (counts == null || counts.Length == 0) return y;
        float bx = x;
        for (int i = 0; i < counts.Length; i++)
        {
            Color prev = GUI.color;
            GUI.color = SwarmVisualDebug.TargetColor(i);
            GUI.DrawTexture(new Rect(bx, y + 2, swatchW, _label.fontSize), _swatch);
            GUI.color = prev;

            _label.normal.textColor = counts[i] > 0 ? Color.white : new Color(1f, 1f, 1f, 0.35f);
            GUI.Label(new Rect(bx + swatchW + 2, y, 34, lineH), counts[i].ToString(), _label);
            bx += swatchW + 30;
        }
        return y + lineH;
    }

    // ---------- helpers ----------
    private void EnsureStyles()
    {
        if (_label == null)
        {
            _label = new GUIStyle(GUI.skin.label) { fontSize = fontSize, richText = false };
        }
        if (_header == null)
        {
            _header = new GUIStyle(GUI.skin.label)
            {
                fontSize = fontSize + 1,
                fontStyle = FontStyle.Bold
            };
            _header.normal.textColor = Color.white;
        }
        _label.fontSize = fontSize;
    }

    private static Texture2D MakeTex(Color c)
    {
        var t = new Texture2D(1, 1);
        t.SetPixel(0, 0, c);
        t.Apply();
        return t;
    }
}

/*
=====================================================================================
 MINIMAL EDITS TO MAKE THE TOGGLES ACTUALLY GATE YOUR EXISTING DRAWS
 (the legend works on its own; these guards make keys 1-6 switch layers off)
=====================================================================================

PIEAS_UAV.cs  (FixedUpdate, ~line 366)
--------------------------------------
    if (SwarmVisualDebug.ShowHeadingRays)
        Debug.DrawRay(UAV.position, UAV.forward * 5f, Color.blue);

    if (currentTarget != null)
    {
        if (SwarmVisualDebug.ShowAimRays)
        {
            Vector3 directionToTarget = (currentTarget.position - UAV.position).normalized;
            Debug.DrawRay(UAV.position, directionToTarget * 5f, Color.red);
        }
    }
    else if (SwarmVisualDebug.ShowAimRays)
    {
        Debug.DrawRay(UAV.position, UAV.forward * 2f, Color.gray);
    }

VisualizerUtils.cs  (Update loop, ~line 20)
-------------------------------------------
    Wrap the whole inner draw block:
        if (!SwarmVisualDebug.ShowCommLinks) continue;   // top of the j-loop body

SwarmManager.cs  (OnDrawGizmos, ~line 3293)
-------------------------------------------
    if (!debugMode || !SwarmVisualDebug.ShowAssignments) return;

    And replace GetTargetColor's body with the shared palette:
        private Color GetTargetColor(int i) => SwarmVisualDebug.TargetColor(i);

VoronoiTargetAssignment.cs  (OnDrawGizmos, ~line 1247)
------------------------------------------------------
    if (!visualizePartitions || !Application.isPlaying || !SwarmVisualDebug.ShowVoronoi) return;

    And:
        Color GetColorForTarget(int i) => SwarmVisualDebug.TargetColor(i);

TargetPositionRandomizer.cs  (OnDrawGizmos, ~line 765)
------------------------------------------------------
    if (!SwarmVisualDebug.ShowTargetMotion) return;   // at top of OnDrawGizmos
=====================================================================================
*/
