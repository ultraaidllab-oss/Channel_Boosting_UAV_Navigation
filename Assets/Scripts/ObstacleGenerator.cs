using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class ObstacleGenerator : MonoBehaviour
{
    public bool Space3D = true;
    public GameObject[] Prefab;
    public float MinSize = 1f;
    public float MaxSize = 10f;
    public int Density = 100;
    [ContextMenu("Generate Obstacles")]
    /*private void Awake()
    {
        if (!Space3D) Random.InitState(9);
        for (int i = 0; i < Density; i++)
        {
            GameObject collidable = Instantiate(Prefab[Random.Range(0, Prefab.Length)], transform);
            float scale = Random.Range(MinSize, MaxSize);
            if (Space3D) collidable.transform.localScale = new Vector3(scale, Random.Range(MinSize, MaxSize), Random.Range(MinSize, MaxSize));
            else collidable.transform.localScale = new Vector3(scale, scale, scale);
            PlaceCollidable(collidable.transform);
        }
    }*/

    public void GenerateObstacles()
    {
        if (!Space3D) Random.InitState(9);

        for (int i = 0; i < Density; i++)
        {
            GameObject collidable = Instantiate(Prefab[Random.Range(0, Prefab.Length)], transform);
            float scale = Random.Range(MinSize, MaxSize);

            if (Space3D)
                collidable.transform.localScale = new Vector3(
                    scale,
                    Random.Range(MinSize, MaxSize),
                    Random.Range(MinSize, MaxSize));
            else
                collidable.transform.localScale = new Vector3(scale, scale, scale);

            PlaceCollidable(collidable.transform);
        }
    }

    private void PlaceCollidable(Transform collidable_transform)
    {
        Vector3 pos = new Vector3(Random.Range(-PIEAS_UAV.EnvironmentRadius, PIEAS_UAV.EnvironmentRadius), Space3D ? Random.Range(-PIEAS_UAV.EnvironmentRadius, PIEAS_UAV.EnvironmentRadius) : 1f, Random.Range(-PIEAS_UAV.EnvironmentRadius, PIEAS_UAV.EnvironmentRadius));
        if (Physics.OverlapBox(pos, collidable_transform.localScale / 2f).Length > 0) PlaceCollidable(collidable_transform);
        else collidable_transform.position = transform.position + pos;
    }
}
