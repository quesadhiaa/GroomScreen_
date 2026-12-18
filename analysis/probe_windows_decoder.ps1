# Does the WINDOWS decoder handle High 4:4:4 Predictive H.264?
#
# Every browser tested decodes it, so if a black screen was real the remaining
# suspect is the OS media stack - which is what runs when someone double-clicks
# an .mp4 in Explorer ("Movies & TV"), and which uses Media Foundation rather
# than the browser's bundled ffmpeg.
#
# Proxy used: the Explorer THUMBNAIL. IShellItemImageFactory asks the shell for a
# frame, and for video the shell goes through the same Media Foundation decode
# path. A file MF cannot decode yields either a failure or the generic film-strip
# icon instead of a real frame. This is also literally what a user sees when they
# open the folder, which makes it the right proxy rather than a clever one.
#
# Distinguishing a real frame from a generic icon: a decoded 800x448 frame is
# wide, and its pixels vary. The generic video icon is square-ish and mostly flat.
# So we report both the aspect ratio and the pixel standard deviation.

Add-Type -TypeDefinition @'
using System;
using System.Drawing;
using System.Runtime.InteropServices;

public static class ShellThumb {
    [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IShellItem { void _a(); void _b(); void _c(); void _d(); }

    [ComImport, Guid("BCC18B79-BA16-442F-80C4-8A59C30C463B"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IShellItemImageFactory {
        void GetImage(SIZE size, int flags, out IntPtr phbm);
    }

    [StructLayout(LayoutKind.Sequential)]
    struct SIZE { public int cx; public int cy; public SIZE(int x,int y){cx=x;cy=y;} }

    [DllImport("shell32.dll", CharSet=CharSet.Unicode, PreserveSig=false)]
    static extern void SHCreateItemFromParsingName(
        string path, IntPtr pbc, ref Guid riid,
        [MarshalAs(UnmanagedType.Interface)] out IShellItemImageFactory ppv);

    [DllImport("gdi32.dll")] static extern bool DeleteObject(IntPtr o);

    // SIIGBF flags. Getting these right is the whole test:
    //   0x00 RESIZETOFIT    - thumbnail if possible, ICON IF NOT. Silent fallback.
    //   0x04 ICONONLY       - never decode; always the generic icon.
    //   0x08 THUMBNAILONLY  - decode or FAIL. No icon substitution.
    //
    // Three calls per file. The permissive one is what Explorer shows. ICONONLY
    // establishes the generic icon's exact signature, so a permissive result
    // that MATCHES it is proved to be a fallback rather than a frame.
    // THUMBNAILONLY is the decisive one: it throws when the decoder cannot
    // produce a frame, which is the question being asked.
    public static string Probe(string path, int flags) {
        Guid iid = new Guid("BCC18B79-BA16-442F-80C4-8A59C30C463B");
        IShellItemImageFactory f;
        SHCreateItemFromParsingName(path, IntPtr.Zero, ref iid, out f);
        IntPtr hbm = IntPtr.Zero;
        f.GetImage(new SIZE(256,256), flags, out hbm);
        if (hbm == IntPtr.Zero) return "NULL_BITMAP";
        try {
            using (Bitmap bmp = Bitmap.FromHbitmap(hbm)) {
                double sum=0, sum2=0; int n=0;
                for (int y=0; y<bmp.Height; y+=2)
                for (int x=0; x<bmp.Width;  x+=2) {
                    Color c = bmp.GetPixel(x,y);
                    double l = 0.299*c.R + 0.587*c.G + 0.114*c.B;
                    sum+=l; sum2+=l*l; n++;
                }
                double mean = sum/n, sd = Math.Sqrt(Math.Max(0, sum2/n - mean*mean));
                return string.Format("{0}x{1} mean={2:F2} stdev={3:F2}",
                                     bmp.Width, bmp.Height, mean, sd);
            }
        } finally { DeleteObject(hbm); }
    }
}
'@ -ReferencedAssemblies System.Drawing -ErrorAction Stop

$root = Split-Path -Parent $PSScriptRoot
$targets = @(
  # $root derived from this script's own location (3c)
  @{ n='No141 master   High 4:4:4 Predictive'; p=(Join-Path $root 'archive/newrig/transformed/D_full/No141_Reunion_v3est.mp4') },
  @{ n='No141 viewcopy High';                  p=(Join-Path $root 'review/No141_Reunion/No141_Reunion.mp4') },
  @{ n='No108 master   Main';                  p=(Join-Path $root 'data/simba/social_grooming/project_folder/videos/No108_Reunion.mp4') }
)

function P($path, $flags) {
    try { [ShellThumb]::Probe($path, $flags) }
    catch {
        $m = $_.Exception.Message
        if ($_.Exception.InnerException) { $m = $_.Exception.InnerException.Message }
        'THREW: ' + ($m -replace '\s+', ' ')
    }
}

'{0,-40} {1,-32} {2,-32} {3}' -f 'file', 'Explorer shows (fallback allowed)', 'THUMBNAILONLY (decode or fail)', 'ICONONLY (generic icon)'
'-' * 140
$icon = $null
foreach ($t in $targets) {
    if (-not (Test-Path $t.p)) { '{0,-40} MISSING' -f $t.n; continue }
    $a = P $t.p 0x00
    $b = P $t.p 0x08
    $c = P $t.p 0x04
    if (-not $icon) { $icon = $c }
    $verdict = if ($a -eq $icon) { '  <- generic icon: MF CANNOT DECODE' } else { '' }
    '{0,-40} {1,-32} {2,-32} {3}{4}' -f $t.n, $a, $b, $c, $verdict
}
''
'Generic icon signature: ' + $icon
'A file whose "Explorer shows" column equals that signature was never decoded.'
