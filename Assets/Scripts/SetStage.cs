using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public enum StageOptions { Stage1, Stage2, Stage3, AllAtOnce};

public class SetStage : MonoBehaviour
{
    [SerializeField]
    public StageOptions Stage;

    private void Awake()
    {
        PIEAS_UAV[] PIEAS_UAVs = transform.GetComponentsInChildren<PIEAS_UAV>();
        if (PIEAS_UAVs != null)
        {
            for (int i = 0; i < PIEAS_UAVs.Length; i++)
            {
                switch (Stage)
                {
                    case StageOptions.Stage1:
                        PIEAS_UAVs[i].Stage1 = true;
                        break;
                    case StageOptions.Stage2:
                        PIEAS_UAVs[i].Stage1 = true;
                        PIEAS_UAVs[i].Stage2 = true;
                        break;
                    case StageOptions.Stage3:
                        PIEAS_UAVs[i].Stage1 = true;
                        PIEAS_UAVs[i].Stage2 = true;
                        PIEAS_UAVs[i].Stage3 = true;
                        break;
                    case StageOptions.AllAtOnce:
                        PIEAS_UAVs[i].Stage1 = true;
                        PIEAS_UAVs[i].Stage2 = true;
                        PIEAS_UAVs[i].Stage3 = true;
                        break;
                }
            }
        }
        PIEAS_UAV_LEARNER[] PIEAS_UAV_LEARNERs = transform.GetComponentsInChildren<PIEAS_UAV_LEARNER>();
        if (PIEAS_UAV_LEARNERs != null)
        {
            for (int i = 0; i < PIEAS_UAV_LEARNERs.Length; i++)
            {
                switch (Stage)
                {
                    case StageOptions.Stage1:
                        PIEAS_UAV_LEARNERs[i].Stage1 = true;
                        break;
                    case StageOptions.Stage2:
                        PIEAS_UAV_LEARNERs[i].Stage1 = true;
                        PIEAS_UAV_LEARNERs[i].Stage2 = true;
                        break;
                    case StageOptions.Stage3:
                        PIEAS_UAV_LEARNERs[i].Stage1 = true;
                        PIEAS_UAV_LEARNERs[i].Stage2 = true;
                        PIEAS_UAV_LEARNERs[i].Stage3 = true;
                        break;
                    case StageOptions.AllAtOnce:
                        PIEAS_UAV_LEARNERs[i].Stage1 = true;
                        PIEAS_UAV_LEARNERs[i].Stage2 = true;
                        PIEAS_UAV_LEARNERs[i].Stage3 = true;
                        break;
                }
            }
        }
    }
}
