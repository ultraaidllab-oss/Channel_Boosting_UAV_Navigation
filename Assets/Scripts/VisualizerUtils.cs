using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class VisualizerUtils : MonoBehaviour
{
    private GameObject[] UAVs;

    void Start()
    {
        UAVs = GameObject.FindGameObjectsWithTag("UAVPosition");
    }

    void Update()
    {
        for(int i=0; i<UAVs.Length; i++)
        {
            for(int j=i+1; j<UAVs.Length; j++)
            {
                if(!SwarmVisualDebug.ShowCommLinks) continue;
                float d = (UAVs[i].transform.position - UAVs[j].transform.position).magnitude;
                if(d > PIEAS_UAV.UAVSize / 2f && d <= PIEAS_UAV.CommunicationRadius)
                {
                    Debug.DrawLine(UAVs[i].transform.position, UAVs[j].transform.position, Color.green);
                }
                else if(d <= PIEAS_UAV.UAVSize / 2f)
                {
                    Debug.DrawLine(UAVs[i].transform.position, UAVs[j].transform.position, Color.red);
                }
            }
        }
    }
}
