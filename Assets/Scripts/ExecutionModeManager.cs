using UnityEngine;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// Manages execution mode switching between:
/// - CTCE: Centralized Training Centralized Execution (SwarmManager assigns targets)
/// - CTDE: Centralized Training Decentralized Execution (Agents choose their own targets)
/// </summary>
public class ExecutionModeManager : MonoBehaviour
{
    public enum ExecutionMode
    {
        CTCE,  // Central assignment (Voronoi/SwarmManager controls target selection)
        CTDE   // Decentralized (Each agent chooses its own target via RL action)
    }

    [Header("Execution Mode Configuration")]
    [SerializeField] private ExecutionMode currentMode = ExecutionMode.CTDE;

    [Header("Mode Switching Settings")]
    [SerializeField] private bool allowRuntimeSwitching = false;
    [SerializeField] private bool switchOnEpisodeStart = false;

    [Header("Curriculum Learning")]
    [SerializeField] private bool enableCurriculum = false;
    [SerializeField] private int ctceEpisodes = 5000;  // First N episodes use CTCE
    [SerializeField] private int hybridEpisodes = 10000; // Next N episodes alternate
                                                         // After hybridEpisodes, fully CTDE

    [Header("Performance-Based Switching")]
    [SerializeField] private bool usePerformanceSwitching = false;
    [SerializeField] private float performanceThreshold = 0.7f; // Switch to CTDE when success rate > threshold
    [SerializeField] private int evaluationWindow = 100; // Episodes to evaluate

    [Header("References")]
    [SerializeField] private SwarmManager swarmManager;
    [SerializeField] private VoronoiTargetAssignment voronoiSystem;

    [Header("Debug")]
    [SerializeField] private bool debugMode = true;

    // Tracking
    private int episodeCount = 0;
    private Queue<bool> recentSuccesses = new Queue<bool>();
    private float currentSuccessRate = 0f;

    // Events
    public System.Action<ExecutionMode> OnModeChanged;

    private void Awake()
    {
        if (swarmManager == null)
            swarmManager = GetComponent<SwarmManager>();

        if (voronoiSystem == null)
            voronoiSystem = GetComponent<VoronoiTargetAssignment>();
    }

    private void Start()
    {
        ApplyExecutionMode(currentMode);

        if (debugMode)
            Debug.Log($"[ExecutionModeManager] Initialized in {currentMode} mode");
    }

    private void OnEnable()
    {
#if UNITY_MLAGENTS
        if (Unity.MLAgents.Academy.IsInitialized)
            Unity.MLAgents.Academy.Instance.OnEnvironmentReset += OnEpisodeBegin;
#endif
    }

    private void OnDisable()
    {
#if UNITY_MLAGENTS
        if (Unity.MLAgents.Academy.IsInitialized)
            Unity.MLAgents.Academy.Instance.OnEnvironmentReset -= OnEpisodeBegin;
#endif
    }

    private void OnEpisodeBegin()
    {
        episodeCount++;

        if (switchOnEpisodeStart && allowRuntimeSwitching)
        {
            DetermineModeForEpisode();
        }
    }

    private void DetermineModeForEpisode()
    {
        ExecutionMode newMode = currentMode;

        if (enableCurriculum)
        {
            newMode = GetCurriculumMode();
        }
        else if (usePerformanceSwitching)
        {
            newMode = GetPerformanceBasedMode();
        }

        if (newMode != currentMode)
        {
            SwitchMode(newMode);
        }
    }

    private ExecutionMode GetCurriculumMode()
    {
        if (episodeCount < ctceEpisodes)
        {
            // Phase 1: Pure CTCE - Learn navigation with fixed assignments
            return ExecutionMode.CTCE;
        }
        else if (episodeCount < ctceEpisodes + hybridEpisodes)
        {
            // Phase 2: Hybrid - Alternate between modes
            return (episodeCount % 2 == 0) ? ExecutionMode.CTCE : ExecutionMode.CTDE;
        }
        else
        {
            // Phase 3: Pure CTDE - Full autonomy
            return ExecutionMode.CTDE;
        }
    }

    private ExecutionMode GetPerformanceBasedMode()
    {
        if (currentSuccessRate >= performanceThreshold)
        {
            return ExecutionMode.CTDE; // Agent is performing well, give autonomy
        }
        return ExecutionMode.CTCE; // Still learning, use centralized control
    }

    public void SwitchMode(ExecutionMode newMode)
    {
        if (newMode == currentMode) return;

        if (debugMode)
            Debug.Log($"[ExecutionModeManager] Switching from {currentMode} to {newMode}");

        currentMode = newMode;
        ApplyExecutionMode(newMode);
        OnModeChanged?.Invoke(newMode);
    }

    private void ApplyExecutionMode(ExecutionMode mode)
    {
        switch (mode)
        {
            case ExecutionMode.CTCE:
                EnableCTCE();
                break;
            case ExecutionMode.CTDE:
                EnableCTDE();
                break;
        }
    }

    private void EnableCTCE()
    {
        // SwarmManager/Voronoi handles target assignment
        if (voronoiSystem != null)
        {
            // Enable centralized assignment
            var field = typeof(VoronoiTargetAssignment).GetField("enableDecentralizedMode",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            field?.SetValue(voronoiSystem, false);
        }

        // Notify all agents to ignore their target selection actions
        if (swarmManager != null)
        {
            foreach (var uav in swarmManager.allUAVs)
            {
                var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
                if (learner != null)
                {
                    learner.SetDecentralizedMode(false);
                }
            }
        }

        if (debugMode)
            Debug.Log("[ExecutionModeManager] CTCE Mode: SwarmManager controls target assignments");
    }

    private void EnableCTDE()
    {
        // Agents control their own target selection via RL actions
        if (voronoiSystem != null)
        {
            // Disable centralized assignment
            var field = typeof(VoronoiTargetAssignment).GetField("enableDecentralizedMode",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            field?.SetValue(voronoiSystem, true);
        }

        // Notify all agents to use their target selection actions
        if (swarmManager != null)
        {
            foreach (var uav in swarmManager.allUAVs)
            {
                var learner = uav.GetComponent<PIEAS_UAV_LEARNER>();
                if (learner != null)
                {
                    learner.SetDecentralizedMode(true);
                }
            }
        }

        if (debugMode)
            Debug.Log("[ExecutionModeManager] CTDE Mode: Agents control their own target assignments");
    }

    /// <summary>
    /// Record episode success for performance-based mode switching
    /// </summary>
    public void RecordEpisodeSuccess(bool success)
    {
        if (!usePerformanceSwitching) return;

        recentSuccesses.Enqueue(success);

        if (recentSuccesses.Count > evaluationWindow)
        {
            recentSuccesses.Dequeue();
        }

        // Calculate success rate
        currentSuccessRate = recentSuccesses.Count(s => s) / (float)recentSuccesses.Count;

        if (debugMode && episodeCount % 100 == 0)
        {
            Debug.Log($"[ExecutionModeManager] Success rate over last {recentSuccesses.Count} episodes: {currentSuccessRate:P0}");
        }
    }

    // Public API
    public ExecutionMode GetCurrentMode() => currentMode;
    public bool IsCTCE() => currentMode == ExecutionMode.CTCE;
    public bool IsCTDE() => currentMode == ExecutionMode.CTDE;

    public void ForceMode(ExecutionMode mode)
    {
        SwitchMode(mode);
    }

    // Inspector helper
    [ContextMenu("Switch to CTCE")]
    private void SwitchToCTCE() => SwitchMode(ExecutionMode.CTCE);

    [ContextMenu("Switch to CTDE")]
    private void SwitchToCTDE() => SwitchMode(ExecutionMode.CTDE);

    [ContextMenu("Toggle Mode")]
    private void ToggleMode()
    {
        SwitchMode(currentMode == ExecutionMode.CTCE ? ExecutionMode.CTDE : ExecutionMode.CTCE);
    }

#if UNITY_EDITOR
    private void OnGUI()
    {
        if (!debugMode) return;
        
        GUILayout.BeginArea(new Rect(10, 10, 300, 150));
        GUILayout.Label($"Execution Mode: {currentMode}", new GUIStyle { fontSize = 16, normal = new GUIStyleState { textColor = Color.white } });
        GUILayout.Label($"Episode: {episodeCount}");
        
        if (usePerformanceSwitching)
        {
            GUILayout.Label($"Success Rate: {currentSuccessRate:P0}");
        }
        
        if (enableCurriculum)
        {
            string phase = episodeCount < ctceEpisodes ? "Phase 1: CTCE Training" :
                          episodeCount < ctceEpisodes + hybridEpisodes ? "Phase 2: Hybrid" :
                          "Phase 3: Full CTDE";
            GUILayout.Label($"Curriculum: {phase}");
        }
        
        GUILayout.EndArea();
    }
#endif
}