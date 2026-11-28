# Build a HEC-RAS land cover layer (HDF + GeoTIFF) from a classified raster with RasMapperLib, then resave it so that
# the /Variables table (Manning's n per class) exists. The n values are written afterwards from Python.
# Run with Windows PowerShell 5.1 (RasMapperLib targets .NET Framework 4.7.2).
#   create_landcover.ps1 <HEC-RAS folder> <raster> <projection .prj> <output .hdf> "<id>=<name>;..." "<xmax>,<xmin>,<ymax>,<ymin>" <cell size>
param([string]$install, [string]$raster, [string]$prj, [string]$out, [string]$classes, [string]$extent, [float]$cell)
$ErrorActionPreference = 'Stop'
[Environment]::CurrentDirectory = $install
$env:PATH = "$install;$install\bin64;$install\x64;" + $env:PATH
foreach ($d in 'Utility.Core.dll', 'Geospatial.Core.dll', 'Geospatial.GDALAssist.dll', 'H5Assist.dll', 'RasMapperLib.dll') {
  [void][Reflection.Assembly]::LoadFrom("$install\$d")
}
[Geospatial.GDALAssist.GDALSetup]::InitializeMultiplatform("$install\GDAL")
[RasMapperLib.SharedData]::SRSFilename = $prj
$proj = [Geospatial.GDALAssist.Projection]::FromFile($prj)
$e = $extent.Split(',') | ForEach-Object { [double]$_ }
$ext = New-Object RasMapperLib.Extent($e[0], $e[1], $e[2], $e[3])

$map = @{}
foreach ($pair in $classes.Split(';')) { $kv = $pair.Split('='); $map[$kv[0]] = $kv[1] }
$names = [string[]]@($map.Keys | Sort-Object { [int]$_ } | ForEach-Object { $map[$_] })
$ids = [int[]]@($map.Keys | Sort-Object { [int]$_ } | ForEach-Object { [int]$_ })

try {
  $lcf = New-Object RasMapperLib.LandCoverFile($raster, $ext, $proj)
  # Raster value -> class name (the table starts with the raster values as names)
  $tbl = $lcf.GetType().GetField('ValueToOutput').GetValue($lcf)
  foreach ($col in $tbl.Columns) { $col.ReadOnly = $false }
  foreach ($row in $tbl.Rows) {
    $key = [string]$row[0]
    if ($key -eq 'NoData') { $key = '0' }
    if (-not $map.ContainsKey($key)) { throw "raster value $key has no class name" }
    $row[1] = $map[$key]
  }
  $lcf.SetNameIDMap($names, $ids)
  $list = New-Object 'System.Collections.Generic.List[RasMapperLib.LandCoverFile]'
  $list.Add($lcf)
  $extra = New-Object 'System.Collections.Generic.List[single[]]'
  $idx = New-Object 'System.Collections.Generic.List[int]'
  $comp = New-Object RasMapperLib.LandCoverComputable($out, $cell, $ext, $list, $names, $ids, [RasMapperLib.LandCoverLayerHelper]::ManningsN(), $extra, $idx)
  $comp.Initialize((New-Object RasMapperLib.Progress.ConsoleDisplayProgress))
  $comp.Run([Utility.Progress.ProgressReporter]::ConsoleWrite())
  $comp.Complete()
  if (-not $comp.Success()) { throw "LandCoverComputable reported failure" }
  $layer = New-Object RasMapperLib.LandCoverLayer($out)
  $layer.Save()
  "success: True"
} catch {
  $_.Exception.ToString()
  exit 1
}
