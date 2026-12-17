using UnityEngine;
using System.Collections.Generic;
#if UNITY_EDITOR
using UnityEditor;
#endif

[ExecuteAlways]
public class CityGenerator : MonoBehaviour
{
    [Header("City Layout")]
    public int blocksX = 8;               // number of “lots” along X
    public int blocksZ = 8;               // number of “lots” along Z
    public float lotSize = 12f;           // size of each lot (building footprint area)
    public float streetWidth = 6f;        // gap between lots (streets - 6m)

    [Header("Building Sizes")]
    public int minFloors = 4;
    public int maxFloors = 40;
    public float floorHeight = 3.2f;      // height per floor
    public Vector2 footprintRandomScale = new Vector2(0.6f, 0.95f); // footprint % of lot (x,z)

    [Header("Height Noise (optional)")]
    public bool useHeightNoise = true;
    public float noiseScale = 0.06f;      // lower = smoother variation
    public float noiseStrengthFloors = 12f;

    [Header("Random")]
    public int seed = 12345;

    [Header("Materials")]
    public Material buildingMaterial;     // optional; will make a gray one if null

    const string kBuildingPrefix = "Bldg_";
    
    [Header("Lot fill (0..1)")]
    [Range(0f, 1f)] public float fillRate = 0.35f;  // 35% of lots get a building 0.35

        
    public float envRadius = 50f;
    // or read from PIEAS_UAV.EnvironmentRadius

    [Header("Auto-fit to PIEAS_UAV.EnvironmentRadius")]
    public bool autoFitToEnvironment = true;
    public enum FitMode { Box, Circle }     // Box = fill clamp cube, Circle = fit inside disc
    public FitMode fitMode = FitMode.Box;

    float EnvRadius => PIEAS_UAV.EnvironmentRadius;


    [Header("Street Grid (Auto-Generated)")]
    public List<Vector3> streetCells = new List<Vector3>();

    void Awake()
    {
        if (streetCells == null || streetCells.Count == 0)
        {
            GenerateCity();
        }
    }

    [ContextMenu("Generate City")]

    public void GenerateCity()
    {
        ClearCity();
        streetCells.Clear();

        if (buildingMaterial == null)
            buildingMaterial = CreateFallbackMaterial();

        var rng = new System.Random(seed);
        float step = lotSize + streetWidth;
        float targetAltitude = 8.0f; // Target altitude in street corridors

        // Generate street intersection and corridor centerline coordinates
        for (int ix = 0; ix <= blocksX; ix++)
        {
            for (int iz = 0; iz <= blocksZ; iz++)
            {
                float xStreet = (ix - blocksX * 0.5f) * step;
                float zStreet = (iz - blocksZ * 0.5f) * step;

                streetCells.Add(new Vector3(xStreet, targetAltitude, zStreet));
            }
        }

        for (int ix = 0; ix < blocksX; ix++)
        {
            for (int iz = 0; iz < blocksZ; iz++)
            {
                if (rng.NextDouble() > fillRate) continue;

                // Center the grid around (0,0)
                float xCenter = (ix - (blocksX - 1) * 0.5f) * step;
                float zCenter = (iz - (blocksZ - 1) * 0.5f) * step;

                // Random footprint within the lot
                float sx = lotSize * Lerp(rng, footprintRandomScale.x, footprintRandomScale.y);
                float sz = lotSize * Lerp(rng, footprintRandomScale.x, footprintRandomScale.y);

                // Height (floors)
                int floors = RandomFloors(rng, ix, iz);
                float height = floors * floorHeight;

                // Make the building GameObject
                var go = GameObject.CreatePrimitive(PrimitiveType.Cube); // MeshFilter+Renderer+BoxCollider included
                go.name = $"{kBuildingPrefix}{ix}_{iz}";
                go.transform.SetParent(transform, false);
                go.layer = 8; // Explicitly set to 'Obstacle' layer so UAVs perceive it


                // Position so it sits on the ground (y = height/2)
                go.transform.localPosition = new Vector3(xCenter, height * 0.5f, zCenter);
                go.transform.localScale = new Vector3(sx, height, sz);

                // Material
                var mr = go.GetComponent<MeshRenderer>();
                if(buildingMaterial != null) mr.sharedMaterial = buildingMaterial;

                // Optional: mark as static for batching/lightmapping
                //GameObjectUtility.SetStaticEditorFlags(go, StaticEditorFlags.BatchingStatic | StaticEditorFlags.ContributeGI);
            }
        }
    }

    [ContextMenu("Clear City")]
    public void ClearCity()
    {
        // delete only our generated children
        for (int i = transform.childCount - 1; i >= 0; i--)
        {
            var c = transform.GetChild(i);
            if (!c.name.StartsWith(kBuildingPrefix)) continue;




#if UNITY_EDITOR
        if (Application.isPlaying) Destroy(c.gameObject);
        else DestroyImmediate(c.gameObject);   // ← safe from a button (not OnValidate)
#else
            DestroyImmediate(c.gameObject);
#endif
        }
    }
    
    int RandomFloors(System.Random rng, int ix, int iz)
    {
        int baseFloors = (int)Mathf.Lerp(minFloors, maxFloors, (float)rng.NextDouble());
        if (useHeightNoise)
        {
            float n = Mathf.PerlinNoise(ix * noiseScale + seed * 0.01f, iz * noiseScale + seed * 0.02f); // 0..1
            baseFloors += Mathf.RoundToInt((n - 0.5f) * noiseStrengthFloors); // add/subtract a few floors
        }
        return Mathf.Clamp(baseFloors, minFloors, maxFloors);
    }

    static float Lerp(System.Random r, float a, float b) => a + (float)r.NextDouble() * (b - a);

    Material CreateFallbackMaterial()
    {
        var m = new Material(Shader.Find("Universal Render Pipeline/Lit"));
        m.name = "Mat_Building_Fallback";
        m.color = new Color(0.75f, 0.75f, 0.78f, 1f); // light gray
        return m;
    }

    // Optional: draw streets in Scene view
    void OnDrawGizmos()
    {
        Gizmos.color = new Color(0.12f, 0.12f, 0.12f, 1f);
        float step = lotSize + streetWidth;
        float width = blocksX * step - streetWidth;
        float depth = blocksZ * step - streetWidth;
        Gizmos.DrawWireCube(transform.position, new Vector3(width, 0.1f, depth));
    }

    /*public void AutoFit()
    {
        float R = envRadius;
        float maxWidth, maxDepth;

        if (fitMode == FitMode.Box)
        {
            // Fill the clamp box [-R, R]
            maxWidth = maxDepth = 2f * R;
        }
        else
        {
            // Fit inside a circle of radius R (use square’s side inside circle)
            maxWidth = maxDepth = R * Mathf.Sqrt(2f);
        }

        // step = lotSize + streetWidth  ⇒  lotSize = step - streetWidth
        float stepX = (maxWidth + streetWidth) / Mathf.Max(1, blocksX);
        float stepZ = (maxDepth + streetWidth) / Mathf.Max(1, blocksZ);

        float targetStep = Mathf.Min(stepX, stepZ);       // keep square-ish lots
        lotSize = Mathf.Max(0.1f, targetStep - streetWidth);
    }*/
    void AutoFitLotSizeToEnvironment()
    {
        float R = Mathf.Max(0.01f, EnvRadius);

        // The maximum total city width/depth allowed
        float maxW, maxD;
        if (fitMode == FitMode.Box)
        {
            // Fit inside clamp box [-R, R]
            maxW = maxD = 2f * R;
        }
        else
        {
            // Fit inside circle of radius R → square side inside circle
            maxW = maxD = R * Mathf.Sqrt(2f); // ≈ 1.414 * R
        }

        // step = lotSize + streetWidth; total = blocks * step - streetWidth
        // ⇒ step = (total + streetWidth) / blocks
        float stepX = (maxW + streetWidth) / Mathf.Max(1, blocksX);
        float stepZ = (maxD + streetWidth) / Mathf.Max(1, blocksZ);

        float targetStep = Mathf.Min(stepX, stepZ);           // keep lots square-ish
        lotSize = Mathf.Max(0.1f, targetStep - streetWidth);  // never negative
    }

}
