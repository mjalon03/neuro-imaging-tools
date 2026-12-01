import ij.ImagePlus;
import ij.process.FloatProcessor;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.lang.reflect.Method;
import java.security.MessageDigest;

// Drive the original StackReg slice routine without its modal parameter dialog.
// The target and globalTransform are updated by the plugin for the next slice.
class StackRegBridge {
    public static void main(String[] args) throws Exception {
        int n = Integer.parseInt(args[1]), h = Integer.parseInt(args[2]), w = Integer.parseInt(args[3]);
        int stride = Math.multiplyExact(4, Math.multiplyExact(w, h));
        double[][] matrix = {{1,0,0},{0,1,0},{0,0,1}};
        double[][] anchors = {{w/2,h/2,1},{w/2,h/4,1},{w/2,3*h/4,1}};
        Class<?> cls = Class.forName("StackReg_");
        try (PrintWriter hashes = new PrintWriter("plugin-hashes.txt")) {
            for (Class<?> pluginClass : new Class<?>[] {cls, Class.forName("TurboReg_")}) {
                String name = pluginClass.getName();
                try (InputStream stream = pluginClass.getResourceAsStream("/" + name + ".class")) {
                    byte[] digest = MessageDigest.getInstance("SHA-256").digest(stream.readAllBytes());
                    hashes.print(name + " ");
                    for (byte b : digest) hashes.printf("%02x", b);
                    hashes.println();
                }
            }
        }
        Object plugin = cls.getDeclaredConstructor().newInstance();
        Method fit = cls.getDeclaredMethod("registerSlice", ImagePlus.class, ImagePlus.class, ImagePlus.class,
            int.class,int.class,int.class,double[][].class,double[][].class,double[].class,int.class);
        fit.setAccessible(true);
        try (FileInputStream input = new FileInputStream(args[0]);
             PrintWriter matrices = new PrintWriter("stackreg.csv")) {
            FileChannel file = input.getChannel();
            file.position(Long.parseLong(args[4]));
            ByteBuffer buf = ByteBuffer.allocate(stride).order(ByteOrder.LITTLE_ENDIAN);
            ImagePlus target = null;
            for (int t=0; t<n; t++) {
                buf.clear();
                while (buf.hasRemaining()) if (file.read(buf) < 0) throw new EOFException();
                buf.flip();
                float[] pixels = new float[h*w];
                buf.asFloatBuffer().get(pixels);
                ImagePlus frame = new ImagePlus("Input", new FloatProcessor(w,h,pixels));
                if (t==0) target = new ImagePlus("StackRegTarget", frame.getProcessor().duplicate());
                else if (fit.invoke(plugin,null,target,frame,w,h,1,matrix,anchors,null,1)==null)
                    throw new IOException("StackReg registration failed at frame " + (t+1));
                for (int row=0; row<3; row++)
                    for (int col=0; col<3; col++) {
                        if (row+col>0) matrices.print(',');
                        matrices.print(matrix[row][col]);
                    }
                matrices.println();
            }
        }
    }
}
