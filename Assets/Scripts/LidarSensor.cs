using UnityEngine;

public class LidarSensor : MonoBehaviour
{
    [Header("Lidar Settings")]

    public int rayCount = 72;

    public float range = 8f;

    public LayerMask obstacleLayer;

    // ===============================
    // METRICS
    // ===============================

    private int totalRayChecks = 0;
    private int detectedObstacleRays = 0;
    private int trueObstacleDetections = 0;
    private float totalObstacleDistance = 0f;
    private int obstacleDistanceSamples = 0;
    private float minimumObstacleDistance = Mathf.Infinity;


    [Header("Visualization")]

    public bool showLaser = true;

    public float lineWidth = 0.03f;

    public Color clearColor = Color.green;

    public Color hitColor = Color.red;


    private float[] distances;

    private LineRenderer[] lasers;



    void Awake()
    {
        distances = new float[rayCount];

        CreateLasers();
        ResetMetrics();
    }



    void CreateLasers()
    {

        lasers = new LineRenderer[rayCount];


        for (int i = 0; i < rayCount; i++)
        {

            GameObject laserObject = new GameObject("LidarRay_" + i);

            laserObject.transform.parent = transform;


            LineRenderer line =
                laserObject.AddComponent<LineRenderer>();


            line.positionCount = 2;

            line.startWidth = lineWidth;
            line.endWidth = lineWidth;


            line.material =
                new Material(Shader.Find("Sprites/Default"));


            line.enabled = showLaser;


            lasers[i] = line;

        }

    }

    public void ResetMetrics()
    {
        totalRayChecks = 0;
        detectedObstacleRays = 0;
        trueObstacleDetections = 0;
        totalObstacleDistance = 0f;
        obstacleDistanceSamples = 0;
        minimumObstacleDistance = Mathf.Infinity;
    }


    public float[] GetSensorData()
    {

        for (int i = 0; i < rayCount; i++)
        {

            float angle = i * (360f / rayCount);


            Vector3 direction =
                Quaternion.Euler(0, angle, 0)
                * transform.forward;



            Vector3 startPoint = transform.position;

            Vector3 endPoint =
                startPoint + direction * range;



            RaycastHit hit;

            totalRayChecks++;

            bool detected =
                Physics.Raycast(
                    startPoint,
                    direction,
                    out hit,
                    range,
                    obstacleLayer
                );



            if (detected)
            {

                distances[i] = hit.distance / range;

                endPoint = hit.point;
                detectedObstacleRays++;
                trueObstacleDetections++;

                totalObstacleDistance += hit.distance;
                obstacleDistanceSamples++;

                if (hit.distance < minimumObstacleDistance)
                {
                    minimumObstacleDistance = hit.distance;
                }


            }
            else
            {

                distances[i] = 1f;

            }



            // Draw laser

            if (showLaser)
            {

                lasers[i].SetPosition(0, startPoint);

                lasers[i].SetPosition(1, endPoint);


                if (detected)
                {
                    lasers[i].material.color = hitColor;
                }
                else
                {
                    lasers[i].material.color = clearColor;
                }

            }

        }


        return distances;

    }



    public float GetNearestObstacleDistance()
    {

        float min = 1f;


        foreach (float d in distances)
        {

            if (d < min)
                min = d;

        }


        return min * range;

    }

    public float GetPrecision()
    {
        if (detectedObstacleRays == 0)
            return 1f;

        return (float)trueObstacleDetections / detectedObstacleRays;
    }

    public float GetAccuracy()
    {
        if (totalRayChecks == 0)
            return 1f;

        return (float)trueObstacleDetections / totalRayChecks;
    }

    public float GetAverageObstacleDistance()
    {
        if (obstacleDistanceSamples == 0)
            return range;

        return totalObstacleDistance / obstacleDistanceSamples;
    }

    public float GetMinimumObstacleDistance()
    {
        if (minimumObstacleDistance == Mathf.Infinity)
            return range;

        return minimumObstacleDistance;
    }

    public int GetDetectedObstacleCount()
    {
        return detectedObstacleRays;
    }

    public int GetTotalRayChecks()
    {
        return totalRayChecks;
    }

    public int GetTrueObstacleDetections()
    {
        return trueObstacleDetections;
    }


}