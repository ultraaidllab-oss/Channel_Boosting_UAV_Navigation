using UnityEngine;

/// <summary>
/// ENHANCED Unified Boundary Manager - Handles boundary constraints for BOTH agents AND targets
/// Ensures consistent coordinate systems across all entities in the environment
/// Version 2.0 - Unified System
/// </summary>
public class UnifiedBoundaryManager
{
    // ===========================
    // CONFIGURATION
    // ===========================

    [System.Serializable]
    public enum BoundaryShape
    {
        Box,            // Rectangular boundaries (default for most cases)
        Sphere,         // Spherical boundaries (uniform radius)
        Cylinder        // Cylindrical boundaries (circular XZ, limited Y)
    }

    private BoundaryShape boundaryShape;
    private float environmentRadius;
    private float minY, maxY;
    private float warningDistance;
    private float criticalDistance;
    private float repulsionForce;
    private bool enableSoftBoundaries;
    private bool enableRepulsiveForces;

    // Boundaries (Box mode)
    private float minX, maxX, minZ, maxZ;

    // Optional: City bounds support
    private BoxCollider cityBounds;
    private bool useCityBounds;

    // ===========================
    // RESULTS STRUCT
    // ===========================

    public struct BoundaryResult
    {
        public Vector3 constrainedMovement;
        public Vector3 safePosition;
        public float rewardPenalty;
        public Vector3 repulsiveForce;
        public float distanceToBoundary;
        public bool isInDangerZone;
        public bool isInWarningZone;
        public bool isOutOfBounds;
        public string warningMessage;
        public BoundaryShape shapeUsed;
    }

    // ===========================
    // CONSTRUCTOR
    // ===========================

    public UnifiedBoundaryManager(
        float envRadius,
        float warningDist = 10f,
        float criticalDist = 5f,
        float repForce = 1.0f,
        bool softBoundaries = true,
        bool repulsiveForces = false,
        BoundaryShape shape = BoundaryShape.Box,
        BoxCollider cityBoundsCollider = null)
    {
        environmentRadius = envRadius;
        warningDistance = warningDist;
        criticalDistance = criticalDist;
        repulsionForce = repForce;
        enableSoftBoundaries = softBoundaries;
        enableRepulsiveForces = repulsiveForces;
        boundaryShape = shape;
        cityBounds = cityBoundsCollider;
        useCityBounds = (cityBounds != null);

        // Set boundaries based on shape
        InitializeBoundaries();
    }

    private void InitializeBoundaries()
    {
        // Always set box boundaries (used as fallback)
        minX = -environmentRadius;
        maxX = environmentRadius;
        minY = 0f;
        maxY = environmentRadius * 0.8f; // 80% of radius for height
        minZ = -environmentRadius;
        maxZ = environmentRadius;

        // If using city bounds, override with actual collider bounds
        if (useCityBounds && cityBounds != null)
        {
            Bounds bounds = cityBounds.bounds;
            minX = bounds.min.x;
            maxX = bounds.max.x;
            minY = bounds.min.y;
            maxY = bounds.max.y;
            minZ = bounds.min.z;
            maxZ = bounds.max.z;

            // Override shape to Box when using city bounds
            boundaryShape = BoundaryShape.Box;
        }
    }

    // ===========================
    // PUBLIC API - Agents & Targets
    // ===========================

    /// <summary>
    /// Comprehensive boundary management - handles all boundary-related calculations
    /// Works for both agents AND targets
    /// </summary>
    public BoundaryResult ProcessBoundaryConstraints(
        Vector3 currentPosition,
        Vector3 desiredMovement,
        string entityName = "",
        bool isTarget = false) // NEW: Distinguish between agents and targets
    {
        BoundaryResult result = new BoundaryResult();
        result.shapeUsed = boundaryShape;

        // 1. Calculate distance to nearest boundary (shape-aware)
        result.distanceToBoundary = GetDistanceToBoundary(currentPosition);

        // 2. Determine zones
        result.isInDangerZone = result.distanceToBoundary < criticalDistance;
        result.isInWarningZone = result.distanceToBoundary < warningDistance && !result.isInDangerZone;
        result.isOutOfBounds = IsOutOfBounds(currentPosition);

        // 3. Calculate constrained movement (shape-aware)
        result.constrainedMovement = CalculateConstrainedMovement(currentPosition, desiredMovement);

        // 4. Calculate repulsive forces (shape-aware)
        result.repulsiveForce = enableRepulsiveForces ? CalculateRepulsiveForce(currentPosition) : Vector3.zero;

        // 5. Calculate safe position (clamped if out of bounds, shape-aware)
        result.safePosition = result.isOutOfBounds ? ClampToBoundaries(currentPosition) : currentPosition;

        // 6. Calculate reward penalty (different for agents vs targets)
        result.rewardPenalty = CalculateBoundaryRewardPenalty(result, isTarget);

        // 7. Generate warning message if needed
        //result.warningMessage = GenerateWarningMessage(result, entityName, isTarget);

        return result;
    }

    /// <summary>
    /// Simplified interface for targets - constrains position to valid space
    /// </summary>
    public Vector3 ConstrainTargetPosition(Vector3 position)
    {
        if (IsOutOfBounds(position))
        {
            return ClampToBoundaries(position);
        }
        return position;
    }

    /// <summary>
    /// Check if a position is safe for spawning entities
    /// </summary>
    public bool IsPositionSafe(Vector3 position, float safetyMarginMultiplier = 0.95f)
    {
        float safetyMargin = environmentRadius * safetyMarginMultiplier;

        switch (boundaryShape)
        {
            case BoundaryShape.Sphere:
                return position.magnitude < safetyMargin;

            case BoundaryShape.Cylinder:
                float radiusXZ = Mathf.Sqrt(position.x * position.x + position.z * position.z);
                return radiusXZ < safetyMargin &&
                       position.y > minY + 0.5f &&
                       position.y < maxY - 0.5f;

            case BoundaryShape.Box:
            default:
                return Mathf.Abs(position.x) < safetyMargin &&
                       position.y > minY + 0.5f &&
                       position.y < maxY * safetyMarginMultiplier &&
                       Mathf.Abs(position.z) < safetyMargin;
        }
    }

    /// <summary>
    /// Get a safe random position within boundaries
    /// </summary>
    public Vector3 GetRandomSafePosition(float minYPos = 1f, float maxYPos = -1f)
    {
        if (maxYPos < 0) maxYPos = maxY * 0.7f; // Default to 70% of max height

        Vector3 position = Vector3.zero;
        int maxAttempts = 20;

        for (int i = 0; i < maxAttempts; i++)
        {
            switch (boundaryShape)
            {
                case BoundaryShape.Sphere:
                    position = Random.insideUnitSphere * environmentRadius * 0.85f;
                    position.y = Mathf.Abs(position.y); // Keep above ground
                    position.y = Mathf.Clamp(position.y, minYPos, maxYPos);
                    break;

                case BoundaryShape.Cylinder:
                    float angle = Random.Range(0f, 2f * Mathf.PI);
                    float radius = Random.Range(0f, environmentRadius * 0.85f);
                    position = new Vector3(
                        Mathf.Cos(angle) * radius,
                        Random.Range(minYPos, maxYPos),
                        Mathf.Sin(angle) * radius
                    );
                    break;

                case BoundaryShape.Box:
                default:
                    position = new Vector3(
                        Random.Range(minX * 0.85f, maxX * 0.85f),
                        Random.Range(minYPos, maxYPos),
                        Random.Range(minZ * 0.85f, maxZ * 0.85f)
                    );
                    break;
            }

            if (IsPositionSafe(position))
            {
                return position;
            }
        }

        // Fallback: return center position at safe height
        return new Vector3(0f, (minYPos + maxYPos) / 2f, 0f);
    }

    // ===========================
    // SHAPE-AWARE BOUNDARY CHECKS
    // ===========================

    private float GetDistanceToBoundary(Vector3 position)
    {
        switch (boundaryShape)
        {
            case BoundaryShape.Sphere:
                return environmentRadius - position.magnitude;

            case BoundaryShape.Cylinder:
                float radiusXZ = Mathf.Sqrt(position.x * position.x + position.z * position.z);
                float distToRadialBoundary = environmentRadius - radiusXZ;
                float distToMinY = position.y - minY;
                float distToMaxY = maxY - position.y;
                return Mathf.Min(distToRadialBoundary, distToMinY, distToMaxY);

            case BoundaryShape.Box:
            default:
                // Distance to each boundary face
                float distToMinX = position.x - minX;
                float distToMaxX = maxX - position.x;
                distToMinY = position.y - minY;
                distToMaxY = maxY - position.y;
                float distToMinZ = position.z - minZ;
                float distToMaxZ = maxZ - position.z;

                return Mathf.Min(distToMinX, distToMaxX, distToMinY, distToMaxY, distToMinZ, distToMaxZ);
        }
    }

    private bool IsOutOfBounds(Vector3 position)
    {
        switch (boundaryShape)
        {
            case BoundaryShape.Sphere:
                return position.magnitude > environmentRadius || position.y < minY;

            case BoundaryShape.Cylinder:
                float radiusXZ = Mathf.Sqrt(position.x * position.x + position.z * position.z);
                return radiusXZ > environmentRadius ||
                       position.y < minY ||
                       position.y > maxY;

            case BoundaryShape.Box:
            default:
                return position.x < minX || position.x > maxX ||
                       position.y < minY || position.y > maxY ||
                       position.z < minZ || position.z > maxZ;
        }
    }

    private Vector3 ClampToBoundaries(Vector3 position)
    {
        switch (boundaryShape)
        {
            case BoundaryShape.Sphere:
                if (position.magnitude > environmentRadius)
                {
                    position = position.normalized * environmentRadius;
                }
                position.y = Mathf.Max(position.y, minY);
                return position;

            case BoundaryShape.Cylinder:
                float radiusXZ = Mathf.Sqrt(position.x * position.x + position.z * position.z);
                if (radiusXZ > environmentRadius)
                {
                    float scale = environmentRadius / radiusXZ;
                    position.x *= scale;
                    position.z *= scale;
                }
                position.y = Mathf.Clamp(position.y, minY, maxY);
                return position;

            case BoundaryShape.Box:
            default:
                return new Vector3(
                    Mathf.Clamp(position.x, minX, maxX),
                    Mathf.Clamp(position.y, minY, maxY),
                    Mathf.Clamp(position.z, minZ, maxZ)
                );
        }
    }

    private Vector3 CalculateConstrainedMovement(Vector3 currentPos, Vector3 desiredMovement)
    {
        if (!enableSoftBoundaries) return desiredMovement;

        Vector3 constrainedMovement = desiredMovement;

        switch (boundaryShape)
        {
            case BoundaryShape.Sphere:
                constrainedMovement = CalculateConstrainedMovementSphere(currentPos, desiredMovement);
                break;

            case BoundaryShape.Cylinder:
                constrainedMovement = CalculateConstrainedMovementCylinder(currentPos, desiredMovement);
                break;

            case BoundaryShape.Box:
            default:
                constrainedMovement = CalculateConstrainedMovementBox(currentPos, desiredMovement);
                break;
        }

        return constrainedMovement;
    }

    private Vector3 CalculateConstrainedMovementBox(Vector3 currentPos, Vector3 desiredMovement)
    {
        Vector3 constrainedMovement = desiredMovement;

        // X-axis constraints
        if (currentPos.x > maxX - warningDistance && desiredMovement.x > 0)
        {
            float reduction = Mathf.Clamp01((maxX - currentPos.x) / warningDistance);
            constrainedMovement.x *= reduction;
        }
        else if (currentPos.x < minX + warningDistance && desiredMovement.x < 0)
        {
            float reduction = Mathf.Clamp01((currentPos.x - minX) / warningDistance);
            constrainedMovement.x *= reduction;
        }

        // Y-axis constraints
        if (currentPos.y > maxY - warningDistance && desiredMovement.y > 0)
        {
            float reduction = Mathf.Clamp01((maxY - currentPos.y) / warningDistance);
            constrainedMovement.y *= reduction;
        }
        else if (currentPos.y < minY + warningDistance && desiredMovement.y < 0)
        {
            float reduction = Mathf.Clamp01((currentPos.y - minY) / warningDistance);
            constrainedMovement.y *= reduction;
        }

        // Z-axis constraints
        if (currentPos.z > maxZ - warningDistance && desiredMovement.z > 0)
        {
            float reduction = Mathf.Clamp01((maxZ - currentPos.z) / warningDistance);
            constrainedMovement.z *= reduction;
        }
        else if (currentPos.z < minZ + warningDistance && desiredMovement.z < 0)
        {
            float reduction = Mathf.Clamp01((currentPos.z - minZ) / warningDistance);
            constrainedMovement.z *= reduction;
        }

        return constrainedMovement;
    }

    private Vector3 CalculateConstrainedMovementSphere(Vector3 currentPos, Vector3 desiredMovement)
    {
        float currentDistance = currentPos.magnitude;
        float distanceToBoundary = environmentRadius - currentDistance;

        if (distanceToBoundary < warningDistance)
        {
            // Calculate movement towards/away from center
            Vector3 directionFromCenter = currentPos.normalized;
            float radialMovement = Vector3.Dot(desiredMovement, directionFromCenter);

            // If moving outward near boundary, reduce movement
            if (radialMovement > 0)
            {
                float reduction = Mathf.Clamp01(distanceToBoundary / warningDistance);
                Vector3 radialComponent = directionFromCenter * radialMovement;
                Vector3 tangentialComponent = desiredMovement - radialComponent;
                return tangentialComponent + radialComponent * reduction;
            }
        }

        // Also constrain Y to minimum
        if (currentPos.y < minY + warningDistance && desiredMovement.y < 0)
        {
            float reduction = Mathf.Clamp01((currentPos.y - minY) / warningDistance);
            desiredMovement.y *= reduction;
        }

        return desiredMovement;
    }

    private Vector3 CalculateConstrainedMovementCylinder(Vector3 currentPos, Vector3 desiredMovement)
    {
        Vector3 constrainedMovement = desiredMovement;

        // Radial constraint (XZ plane)
        float radiusXZ = Mathf.Sqrt(currentPos.x * currentPos.x + currentPos.z * currentPos.z);
        float distanceToRadialBoundary = environmentRadius - radiusXZ;

        if (distanceToRadialBoundary < warningDistance && radiusXZ > 0.01f)
        {
            Vector2 directionFromCenter = new Vector2(currentPos.x, currentPos.z).normalized;
            Vector2 movementXZ = new Vector2(desiredMovement.x, desiredMovement.z);
            float radialMovement = Vector2.Dot(movementXZ, directionFromCenter);

            if (radialMovement > 0) // Moving outward
            {
                float reduction = Mathf.Clamp01(distanceToRadialBoundary / warningDistance);
                Vector2 radialComponent = directionFromCenter * radialMovement;
                Vector2 tangentialComponent = movementXZ - radialComponent;
                Vector2 constrainedXZ = tangentialComponent + radialComponent * reduction;

                constrainedMovement.x = constrainedXZ.x;
                constrainedMovement.z = constrainedXZ.y;
            }
        }

        // Y-axis constraints (same as box)
        if (currentPos.y > maxY - warningDistance && desiredMovement.y > 0)
        {
            float reduction = Mathf.Clamp01((maxY - currentPos.y) / warningDistance);
            constrainedMovement.y *= reduction;
        }
        else if (currentPos.y < minY + warningDistance && desiredMovement.y < 0)
        {
            float reduction = Mathf.Clamp01((currentPos.y - minY) / warningDistance);
            constrainedMovement.y *= reduction;
        }

        return constrainedMovement;
    }

    private Vector3 CalculateRepulsiveForce(Vector3 position)
    {
        Vector3 repulsiveForceVector = Vector3.zero;
        float safeMargin = warningDistance;

        switch (boundaryShape)
        {
            case BoundaryShape.Sphere:
                repulsiveForceVector = CalculateRepulsiveForceSphere(position, safeMargin);
                break;

            case BoundaryShape.Cylinder:
                repulsiveForceVector = CalculateRepulsiveForceCylinder(position, safeMargin);
                break;

            case BoundaryShape.Box:
            default:
                repulsiveForceVector = CalculateRepulsiveForceBox(position, safeMargin);
                break;
        }

        return repulsiveForceVector;
    }

    private Vector3 CalculateRepulsiveForceBox(Vector3 position, float safeMargin)
    {
        Vector3 force = Vector3.zero;

        // X-axis boundaries
        if (position.x > maxX - safeMargin)
        {
            float distance = maxX - position.x;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.x -= strength;
        }
        else if (position.x < minX + safeMargin)
        {
            float distance = position.x - minX;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.x += strength;
        }

        // Y-axis boundaries
        if (position.y > maxY - safeMargin)
        {
            float distance = maxY - position.y;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.y -= strength;
        }
        else if (position.y < minY + safeMargin)
        {
            float distance = position.y - minY;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.y += strength;
        }

        // Z-axis boundaries
        if (position.z > maxZ - safeMargin)
        {
            float distance = maxZ - position.z;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.z -= strength;
        }
        else if (position.z < minZ + safeMargin)
        {
            float distance = position.z - minZ;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.z += strength;
        }

        return force;
    }

    private Vector3 CalculateRepulsiveForceSphere(Vector3 position, float safeMargin)
    {
        float currentDistance = position.magnitude;
        float distanceToBoundary = environmentRadius - currentDistance;

        Vector3 force = Vector3.zero;

        if (distanceToBoundary < safeMargin)
        {
            float strength = repulsionForce * (1f - Mathf.Clamp01(distanceToBoundary / safeMargin));
            force = -position.normalized * strength;
        }

        // Also repel from ground
        if (position.y < minY + safeMargin)
        {
            float distance = position.y - minY;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.y += strength;
        }

        return force;
    }

    private Vector3 CalculateRepulsiveForceCylinder(Vector3 position, float safeMargin)
    {
        Vector3 force = Vector3.zero;

        // Radial repulsion
        float radiusXZ = Mathf.Sqrt(position.x * position.x + position.z * position.z);
        float distanceToRadialBoundary = environmentRadius - radiusXZ;

        if (distanceToRadialBoundary < safeMargin && radiusXZ > 0.01f)
        {
            float strength = repulsionForce * (1f - Mathf.Clamp01(distanceToRadialBoundary / safeMargin));
            Vector2 direction = new Vector2(-position.x, -position.z).normalized;
            force.x = direction.x * strength;
            force.z = direction.y * strength;
        }

        // Y-axis repulsion (same as box)
        if (position.y > maxY - safeMargin)
        {
            float distance = maxY - position.y;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.y -= strength;
        }
        else if (position.y < minY + safeMargin)
        {
            float distance = position.y - minY;
            float strength = repulsionForce * (1f - Mathf.Clamp01(distance / safeMargin));
            force.y += strength;
        }

        return force;
    }

    private float CalculateBoundaryRewardPenalty(BoundaryResult result, bool isTarget)
    {
        float penalty = 0f;

        // Targets get softer penalties (they're supposed to move around)
        float severityMultiplier = isTarget ? 0.5f : 1.0f;

        if (result.isOutOfBounds)
        {
            penalty = -0.5f * severityMultiplier; // Severe penalty for being out of bounds
        }
        else if (result.isInDangerZone)
        {
            float severity = 1f - (result.distanceToBoundary / criticalDistance);
            penalty = -0.3f * severity * severityMultiplier; // Strong penalty in danger zone
        }
        else if (result.isInWarningZone)
        {
            float severity = 1f - (result.distanceToBoundary / warningDistance);
            penalty = -0.1f * severity * severityMultiplier; // Moderate penalty in warning zone
        }
        else if (result.distanceToBoundary > warningDistance * 2f)
        {
            penalty = 0.005f * severityMultiplier; // Small reward for staying in safe zone
        }

        return Mathf.Clamp(penalty, -0.5f, 0.01f);
    }

    private string GenerateWarningMessage(BoundaryResult result, string entityName, bool isTarget)
    {
        string entityType = isTarget ? "TARGET" : "AGENT";

        if (result.isOutOfBounds)
            return $"{entityName} ({entityType}): OUT OF BOUNDS! Distance: {result.distanceToBoundary:F2} Shape: {result.shapeUsed}";
        else if (result.isInDangerZone)
            return $"{entityName} ({entityType}): DANGER ZONE! Distance: {result.distanceToBoundary:F2} Shape: {result.shapeUsed}";
        else if (result.isInWarningZone)
            return $"{entityName} ({entityType}): Warning zone. Distance: {result.distanceToBoundary:F2} Shape: {result.shapeUsed}";

        return "";
    }

    public Vector3 GetSafestDirection(Vector3 currentPosition)
    {
        // Calculate direction towards center of environment
        Vector3 centerPosition = new Vector3(0f, environmentRadius * 0.4f, 0f);
        return (centerPosition - currentPosition).normalized;
    }

    // ===========================
    // GETTERS & CONFIGURATION
    // ===========================

    public BoundaryShape GetBoundaryShape() => boundaryShape;
    public float GetEnvironmentRadius() => environmentRadius;
    public Vector3 GetBoundsMin() => new Vector3(minX, minY, minZ);
    public Vector3 GetBoundsMax() => new Vector3(maxX, maxY, maxZ);
    public bool IsUsingCityBounds() => useCityBounds;

    /// <summary>
    /// Update boundary shape at runtime (useful for curriculum learning)
    /// </summary>
    public void SetBoundaryShape(BoundaryShape newShape)
    {
        boundaryShape = newShape;
    }

    /// <summary>
    /// Scale environment size at runtime
    /// </summary>
    public void SetEnvironmentRadius(float newRadius)
    {
        environmentRadius = newRadius;
        InitializeBoundaries();
    }
}