using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class CameraMover : MonoBehaviour
{
    private const float DISTANCE_MARGIN = 100.0f;

    private Vector3 middlePoint;
    private float distanceBetweenPlayers;
    private float cameraDistance;
    private float aspectRatio;
    private float tanFov;
    private GameObject[] UAVs;
    private GameObject Destination;

    void Start()
    {
        aspectRatio = Screen.width / Screen.height;
        tanFov = Mathf.Tan(Mathf.Deg2Rad * Camera.main.fieldOfView / 2.0f);
        UAVs = GameObject.FindGameObjectsWithTag("UAVPosition");
        Destination = GameObject.FindGameObjectWithTag("Destination");
    }

    void Update()
    {
        // Position the camera in the center.
        Vector3 newCameraPos = Camera.main.transform.position;
        newCameraPos.x = middlePoint.x;
        Camera.main.transform.position = newCameraPos;

        // Find the middle point between players.
        middlePoint = Vector3.zero;
        for(int i=0; i<UAVs.Length; i++)
        {
            middlePoint += UAVs[i].transform.position;
        }
        middlePoint += Destination.transform.position;
        middlePoint /= (UAVs.Length + 1f);

        // Calculate the new distance.
        distanceBetweenPlayers = 10f;
        cameraDistance = (distanceBetweenPlayers / 2.0f / aspectRatio) / tanFov;

        // Set camera to new position.
        Vector3 dir = (Camera.main.transform.position - middlePoint).normalized;
        Camera.main.transform.position = middlePoint + dir * (cameraDistance + DISTANCE_MARGIN);
    }
}
