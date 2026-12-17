using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class DestinationMover : MonoBehaviour
{
    public float velocidadMax;  // Maximum speed
    public Transform target;    // The target to move towards

    public float ObstacleDetectionRange = 3f;  // Range to detect obstacles
    public LayerMask ObstacleLayer;  // Layer to detect obstacles

    private void Start()
    {
        // Ensure a target is assigned
        if (target == null)
        {
            Debug.LogError("Target is not assigned. Please assign a target.");
        }
    }

    private void Update()
    {
        if (target == null)
        {
            return;
        }

        // Calculate direction towards the target
        Vector3 direction = (target.position - transform.position).normalized;

        // Check for obstacles in front of the object
        if (IsObstacleDetected(direction))
        {
            AvoidObstacle();
        }
        else
        {
            // Move towards the target if no obstacles are detected
            transform.position += direction * velocidadMax * Time.deltaTime;
        }

        // Smoothly rotate towards the target
        Quaternion targetRotation = Quaternion.LookRotation(direction);
        transform.rotation = Quaternion.Slerp(transform.rotation, targetRotation, Time.deltaTime * 5f); // Adjust rotation speed
    }

    // Method to check if there is an obstacle in the path
    bool IsObstacleDetected(Vector3 direction)
    {
        RaycastHit hit;
        // Raycast in the direction of movement
        if (Physics.Raycast(transform.position, direction, out hit, ObstacleDetectionRange, ObstacleLayer))
        {
            // If an obstacle is detected in front of the object, return true
            return true;
        }
        return false;
    }

    // Method to avoid the obstacle by changing direction
    void AvoidObstacle()
    {
        // Simple avoidance: adjust direction to the left or right
        Vector3 avoidanceDirection = Vector3.Cross(Vector3.up, transform.forward);  // Perpendicular direction
        Vector3 newDirection = Vector3.Lerp(transform.forward, avoidanceDirection, 0.5f).normalized;  // Blend current direction with avoidance direction

        // Move in the new direction to avoid the obstacle
        transform.position += newDirection * velocidadMax * Time.deltaTime;
    }
}
