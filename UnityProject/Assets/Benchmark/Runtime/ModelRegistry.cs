using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;

namespace UAIB
{
    [Serializable]
    public class RegistryItem
    {
        public string id;
        public ModelAsset asset;
    }

    /// <summary>ModelAsset references for the Standalone Player (built by the Editor from the manifest).</summary>
    public class ModelRegistry : ScriptableObject
    {
        public const string ResourcePath = "UAIB/ModelRegistry";
        public List<RegistryItem> items = new();
    }
}
